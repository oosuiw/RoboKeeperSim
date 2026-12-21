"""One selector shared by the GUI, batch tools and simulator workers."""
import os


def response_mode(sensor):
    mode = sensor.get('ball_response', 'auto')
    if mode == 'auto':
        mode = os.environ.get('RKSIM_BALL_RESPONSE', 'auto')
    if mode == 'auto':
        return 'empirical' if sensor.get('empirical_ball', False) else 'raycast'
    if mode not in ('raycast', 'empirical', 'kick_v2', 'kick_v3'):
        raise ValueError(f'Invalid Airy ball response {mode!r}')
    return mode
