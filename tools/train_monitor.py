"""Read-only terminal view and validation plateau rule for continuous PPO."""
import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

INTERVAL = 512
VALIDATION_SHOTS = 120
PATIENCE = 8
MIN_SHOTS = 1024


def history(path, limit=None):
    if not path.is_file():
        return []
    rows = []
    with path.open('rb') as f:
        if limit:
            # Do not rescan a long training log on every redraw.
            f.seek(max(0, path.stat().st_size - limit*8192))
        for line in f:
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeError):
                continue  # partial write or first partial line
    return rows[-limit:] if limit else rows


def comparable(a, b):
    """Keep different seeds, reward versions and shot distributions separate."""
    return bool(a and b and a.get('simulated_motor') and b.get('simulated_motor')
                and all(a.get(key) == b.get(key)
                        for key in ('shots', 'seed', 'protocol', 'reward_version')))


def plateau(rows, patience=PATIENCE, minimum=MIN_SHOTS):
    """Only distinct, equally sized fixed-seed motor validations count."""
    if not rows:
        return dict(stale=0, converged=False, stable=False, patience=patience, minimum=minimum)
    data = {}
    for r in rows:
        if comparable(r, rows[-1]):
            data[r['trained_shots']] = r
    best_hits = best_reward = -float('inf')
    stale = 0
    for r in data.values():
        improved = r['correct'] > best_hits or r['mean_reward'] > best_reward + .25
        if improved:
            best_hits = max(best_hits, r['correct'])
            best_reward = max(best_reward, r['mean_reward'])
        stale = 0 if improved else stale + 1
    window = list(data.values())[-patience:]
    half = patience // 2
    def shift(key):
        return abs(mean(r[key] for r in window[:half]) - mean(r[key] for r in window[half:]))
    stable = (len(window) == patience and shift('correct') <= 1 and shift('mean_reward') <= 1.
              and all(r.get('emitted', 1) > 0 for r in window))
    return dict(stale=stale, patience=patience, minimum=minimum, stable=stable,
                converged=bool(stable and stale >= patience and rows[-1]['trained_shots'] >= minimum))


# The viewer is also used in the standalone AppImage. Keep it stdlib-only.
def cells(text):
    """Hangul occupies two terminal columns. SGR sequences occupy none."""
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1
               for c in SGR.sub('', text) if not unicodedata.combining(c))


SGR = re.compile(r'\x1b\[[0-9;]*m')
CYAN, GOLD, GREEN, RED, MUTED, BOLD = '1;96', '1;93', '1;92', '1;91', '38;5;248', '1'


def fit(text, size, right=False):
    """Pad or crop a label without splitting a Hangul character or ANSI code."""
    length = cells(text)
    if length <= size:
        spaces = ' ' * (size - length)
        return spaces + text if right else text + spaces
    plain = SGR.sub('', text)
    out, n = [], 0
    for char in plain:
        n += cells(char)
        if n > size:
            break
        out.append(char)
    return ''.join(out)


def between(left, right, width):
    return fit(left, max(0, width - cells(right))) + right if cells(left+right) <= width else fit(left, width)


def chart(points, width, height, paint, color, percent=False):
    """Plot (cumulative shots, value) pairs in 2 x 4 dot terminal cells."""
    if not points:
        return ['  데이터 대기 중'] + [''] * height
    if len(points) == 1:
        x, v = points[0]
        return [paint(f'  ● {x:,}슛   {v:.1f}%' if percent else f'  ● {x:,}슛   {v:+.2f}', color),
                '  다음 기록부터 추이를 표시합니다'] + [''] * (height-1)
    first, last = points[0][0], points[-1][0]
    cols = width - 8
    xmax, ymax = cols*2-1, height*4-1
    lo, hi = min(v for _, v in points), max(v for _, v in points)
    pad = max(.1, (hi-lo)*.05)
    lo, hi = lo-pad, hi+pad
    if percent:
        lo, hi = max(0., lo), min(100., hi)
    grid = [[0]*cols for _ in range(height)]
    dots = ((1, 2, 4, 64), (8, 16, 32, 128))
    prev = None
    markers = set()
    for shot, value in points:
        x = max(0, min(xmax, round(xmax*(shot-first)/max(1, last-first))))
        y = round(ymax*(hi-value)/(hi-lo))
        u, v = prev or (x, y)
        steps = max(1, abs(x-u), abs(y-v))
        for step in range(steps+1):
            i = round(u+(x-u)*step/steps)
            j = round(v+(y-v)*step/steps)
            grid[j//4][i//2] |= dots[i%2][j%4]
        prev = x, y
        if len(points) <= cols//3:
            markers.add((x//2,y//4))
    lines = []
    ticks = {0, height-1}
    zero = round(hi*(height-1)/(hi-lo))
    show_zero = lo < 0 < hi and 1 < zero < height-2
    if height >= 5:
        ticks.add(zero if show_zero else height//2)
    for i, row in enumerate(grid):
        v = hi-i*(hi-lo)/(height-1)
        label = (f'{v:5.1f}%' if percent else f'{v:6.1f}') if i in ticks else ' '*6
        graph = ''.join('●' if (x,i) in markers else chr(0x2800+b) if b else ' '
                        for x,b in enumerate(row))
        if show_zero and i == zero:
            label = '   0.0'
            graph = ''.join('·' if c==' ' and x%3==0 else c for x,c in enumerate(graph))
        lines.append(paint(label+' │', MUTED)+paint(graph.rstrip(), color))
    lines.append(' '*8 + paint(between(f'{first:,}슛', f'{last:,}슛', cols), MUTED))
    return lines


@lru_cache(maxsize=2)
def _read_log(path, limit, updated):
    # Only the viewer caches the parsed log. A new write invalidates the key.
    return history(path, limit)


def _tail(path, limit):
    try:
        return _read_log(path, limit, path.stat().st_mtime_ns)
    except OSError:
        return []


def render(root, width=84, height=26, *, color=False, metric='reward'):
    def read(name):
        try:
            return json.loads((root/name).read_text())
        except (OSError, ValueError):
            return {}

    def paint(s, style):
        return f'\033[{style}m{s}\033[0m' if color and s else s

    stats = read('progress.json')
    rows = _tail(root/'training.jsonl', 420)
    checks = [v for v in _tail(root/'validation.jsonl', 128) if v.get('simulated_motor')]
    # Like the plateau rule, use the last evaluation at each checkpoint.
    if checks:
        by_shot = {r['trained_shots']: r for r in checks if comparable(r, checks[-1])}
        checks = [by_shot[n] for n in sorted(by_shot)]
    best = read('best.json')
    recent = rows[-100:]
    state = stats.get('state', 'waiting')
    if state in ('holdout', 'starting', 'training', 'validating', 'tuning', 'resizing') and stats.get('pid') and not Path('/proc', str(stats['pid'])).exists():
        state = 'inactive'
    names = dict(holdout='독립 평가 중', starting='준비', tuning='병렬 성능 측정 중', resizing='병렬 축소 중', training='학습 중',
                 validating='검증 중', stopped='정지', converged='검증 정체로 종료', error='오류', inactive='실행 종료', waiting='대기')
    status_color = GREEN if state=='training' else RED if state=='error' else GOLD
    status = paint('● '+names.get(state, state), status_color)
    if state in ('validating', 'holdout'):
        p = read('holdout_progress.json' if state == 'holdout' else 'validation_progress.json')
        status += f"  {p.get('done',0)}/{p.get('shots','—')}슛"
    margin = 2 if width>=90 else 1
    w = max(1, min(width-2*margin, 172))
    wide = w >= 91
    title = paint('RoboKeeperSim', BOLD) + '  ' + paint('PPO', CYAN)
    stamp = stats.get('time','').split('T')[-1][:8]
    rule = paint('─'*w, MUTED)
    total = stats.get('shots',0)
    workers = stats.get('workers',1)
    info = f"누적 {total:,}슛   이번 실행 +{stats.get('count',0):,}슛   갱신 {stats.get('updates',0):,}회"
    config = f"병렬 {workers}개   PPO 배치 {stats.get('batch_size',8)}슛"
    if w < 68:
        info = f"누적 {total:,}슛   갱신 {stats.get('updates',0):,}회"
    lines = [between(title+'    '+status, paint('기록 '+stamp, MUTED) if stamp else '', w),
             between(info, config, w)]
    if state=='error':
        lines.append(paint('오류 내역은 background.log에서 확인하세요.', RED))
    if w < 55 or height < 14:
        lines[0] = status+'   '+paint('RoboKeeperSim',BOLD)
        lines[1] = f'{total:,}슛  ·  병렬 {workers}개'
        if recent:
            lines.append(f"학습 첫 정답 {mean(r['first_correct'] for r in recent):.1%}")
            lines.append(f"평균 보상 {mean(r['reward'] for r in recent):+.2f}")
        if checks:
            lines.append(f"검증 첫 정답 {checks[-1]['correct']}/{checks[-1]['shots']}")
        lines.append('창을 넓히면 그래프가 표시됩니다')
        lines.append('q  닫기')
        return '\n'.join(fit(s, w).rstrip() for s in lines[:max(1,height-1)])

    def training(batch):
        scans = sum(r.get('scan_count',0) for r in batch)
        return dict(correct=sum(r['first_correct'] for r in batch), shots=len(batch),
                    scan_accuracy=sum(r.get('scan_correct',0) for r in batch)/scans if scans else None,
                    mean_reward=mean(r['reward'] for r in batch), changes_per_shot=mean(r['changes'] for r in batch))

    def table_row(name, note, record=None, style=''):
        if record is None:
            values = ['첫 정답률','스캔 정답률' if wide else '스캔 정답','평균 보상','지령 변경/슛' if wide else '변경/슛']
        else:
            n, hits = record['shots'], record['correct']
            acc = record.get('scan_accuracy')
            values = [f'{hits/n:.1%}' + (f'  ({hits}/{n})' if wide else ''),
                      '—' if acc is None else f'{acc:.1%}', f"{record['mean_reward']:+.2f}",
                      f"{record['changes_per_shot']:.2f}회"]
        if wide:
            extra = (w-91)//5
            widths = [20+extra,15+extra,14+extra,13+extra]
        else:
            extra = max(0,(w-66)//5)
            widths = [11+extra,11+extra,11+extra,10+extra]
        label_width = w - sum(widths)
        label = fit(name, (12 + extra//2) if wide else 10)
        if label_width>=21:
            label += note
        return paint(fit(label,label_width),style) + ''.join(
            paint(fit(value,col,True),style if i==0 or not record else BOLD if style in (CYAN,GOLD) else MUTED)
            for i,(col,value) in enumerate(zip(widths,values)))

    if height>=26:
        lines.append('')
    lines += [table_row('구분','기준',style=MUTED),rule]
    if recent:
        lines.append(table_row('최근 학습',f'{len(recent)}슛',training(recent),CYAN))
        if len(rows)>=200 and height>=21:
            lines.append(table_row('직전 학습','100슛',training(rows[-200:-100]),MUTED))
    else:
        lines.append('학습 데이터 대기 중')
    if checks:
        last = checks[-1]
        lines.append(table_row('최근 검증',f"{last['trained_shots']:,}슛 시점",last,GOLD))
        if comparable(best, last) and height>=19:
            lines.append(table_row('최고 검증',f"{best['trained_shots']:,}슛 시점",best,MUTED))
    else:
        lines.append('고정 검증 데이터 대기 중')

    if checks and height >= 23 and 'sparse_shots' in last:
        timing = f"첫 발행 정시 {last['on_time']}/{last['shots']}   한 점 정시 {last['sparse_on_time']}/{last['sparse_shots']}"
        if w >= 75:
            timing += f"   조기 {last['early']} · 지연 {last['late']} · 미발행 {last['missing']}"
        lines.append(paint(timing, MUTED))

    footer = []
    if stats.get('patience'):
        count, patience = stats['stale'], stats['patience']
        filled = min(12, round(12*count/patience))
        bar = paint('━'*filled,GOLD)+paint('─'*(12-filled),MUTED)
        stability = '충족' if stats['stable'] else '확인 중'
        line = f'검증 정체  {bar}  {count}/{patience}회    안정성 {stability}'
        if w >= 76:
            line += f"    최소 {stats['minimum']:,}슛 " + ('충족' if total>=stats['minimum'] else '미달')
        footer.append(line)
    rates = stats.get('benchmark',{})
    if rates and (height>=21 or state=='tuning'):
        peak = max(rates, key=rates.get)
        speed = f'초기 측정 최고 {peak}개 환경  {rates[peak]:.3f} 슛/초'
        footer.append(paint(between(speed, f"환경 한도 {stats.get('worker_limit',workers)}개   병렬 축소 {stats.get('reductions',0)}회",w),MUTED))
    reward = metric == 'reward'
    keys = paint('[1] 보상', CYAN if reward else MUTED)+'   '+paint('[2] 첫 정답률', MUTED if reward else CYAN)
    footer += [rule, between(keys, 'q 닫기  ·  백그라운드 학습 유지' if w<78 else 'q 또는 Ctrl+C  화면 닫기  ·  백그라운드 학습 유지', w)]
    window = 32 if reward else 100
    key = 'reward' if reward else 'first_correct'
    values = [float(r[key])*(1 if reward else 100) for r in rows]
    series = []
    for i in range(max(0,len(rows)-320),len(rows)):
        v = mean(values[max(0,i+1-window):i+1])
        series.append((rows[i].get('total',i+1),v))
    fixed = [(r['trained_shots'],r['mean_reward'] if reward else 100*r['correct']/r['shots']) for r in checks]
    label = '평균 보상' if reward else '첫 정답률'
    side = w>=76 or (height<24 and w>=62)
    gap = 5
    cw = (w-gap)//2 if side else w
    panels = 1 if side else 2
    free = height-1-len(lines)-len(footer)
    if free>=panels*5+2:
        lines.append('')
        footer.insert(0,'')
        free -= 2
    h = min(16, free//panels-2)
    def panel(data, heading, style):
        value = ''
        if data:
            value = f'{label} {data[-1][1]:+.2f}' if reward else f'{label} {data[-1][1]:.1f}%'
        if cells(heading+value)+1 > cw:
            heading = heading.replace('  ·  ', ' ')
        if cells(heading+value)+1 > cw:
            value = value.removeprefix(label+' ')
        return [between(paint(heading,style),paint(value,BOLD),cw)] + chart(data,cw,h,paint,style,not reward)
    if h>=3:
        left = panel(series, f'학습  ·  {min(len(rows),window) or window}슛 이동평균',CYAN)
        right = panel(fixed,'고정 검증',GOLD)
        if side:
            lines.extend(fit(a,cw)+' '*gap+b for a,b in zip(left,right))
        else:
            lines.extend(left+right)
    elif free>0 and recent:
        lines.append(f"최근 {len(recent)}슛 평균 보상 {mean(r['reward'] for r in recent):+.2f}")
    lines += footer
    return '\n'.join(' '*margin+fit(s,w).rstrip() for s in lines[:height-1])


def main():
    root = Path(os.environ.get('RKSIM_RESULTS') or Path.home()/'RoboKeeperSim_results')/'continuous_v5'
    interactive = sys.stdout.isatty() and '--once' not in sys.argv and os.environ.get('TERM')!='dumb'
    if not interactive:
        print(render(root, *shutil.get_terminal_size((100,28))))
        return
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    metric = 'reward'
    try:
        if settings:
            tty.setcbreak(fd)
        print('\033[?1049h\033[?25l',end='')
        previous = None
        while True:
            size = shutil.get_terminal_size((100,28))
            screen = render(root, *size, color='NO_COLOR' not in os.environ, metric=metric)
            if (screen,size) != previous:
                print('\033[H'+'\033[K\r\n'.join(screen.splitlines())+'\033[K\033[J',end='',flush=True)
                previous = screen,size
            if not settings:
                time.sleep(2)
            elif select.select([fd],[],[],2)[0]:
                key = os.read(fd,1)
                if key in (b'q',b'Q',b''):
                    break
                if key in (b'1',b'2'):
                    metric = 'reward' if key==b'1' else 'accuracy'
    except KeyboardInterrupt:
        pass
    finally:
        if settings:
            termios.tcsetattr(fd,termios.TCSADRAIN,settings)
        print('\033[0m\033[?25h\033[?1049l',end='',flush=True)


if __name__ == '__main__':
    main()
