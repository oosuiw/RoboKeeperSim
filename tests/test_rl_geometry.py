"""Beam compatibility and range-image reconstruction without Torch, ROS or GPU."""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rl.common import (LEGACY_GEOMETRY, SENSORS, current_geometry_id, load_crop_index,
                       frame_points, save_crop_index)
from rl.data import chunk_geometry, dataset_geometry, load_chunk, FCOL

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def perception():
    # Exercise production preprocessing/version guards without the optional Torch dependency.
    tree = ast.parse((ROOT/'rl/perc.py').read_text())
    names = {'configure_geometry','make_bg','load_bg','load_checkpoint','frame_input','Frames'}
    tree.body = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    ns = dict(np=np,os=os,ROOT=str(ROOT),SENSORS=SENSORS,LEGACY_GEOMETRY=LEGACY_GEOMETRY,
              load_crop_index=load_crop_index,frame_points=frame_points,dataset_geometry=dataset_geometry,
              load_chunk=load_chunk,FCOL=FCOL,CI=load_crop_index(),GEOMETRY_ID=current_geometry_id(),
              torch=SimpleNamespace(utils=SimpleNamespace(data=SimpleNamespace(IterableDataset=object,get_worker_info=lambda:None)),from_numpy=lambda x:x))
    exec(compile(tree,'production perception preprocessing','exec'),ns)
    return ns


def chunk(path, geometry=None):
    fields = dict(shots='[]',frames=np.zeros((2,12)),traj=np.zeros((0,5)),
                  dist=np.full((2,48,448),8500,np.uint32),ent=np.zeros((2,48,448),np.uint8))
    fields['frames'][1,FCOL['sensor']] = 1
    if geometry is not None:fields['geometry_id'] = geometry
    np.savez_compressed(path,**fields)
    return str(path)


@pytest.mark.parametrize('sensor',[0,1])
def test_new_crop_reproduces_independent_saved_native_sdk_surface_points(sensor):
    ci=load_crop_index();key=SENSORS[sensor];c=ci[key]
    dist=np.zeros((48,448),np.uint32);expected={}
    fixture=json.loads((ROOT/'tests/data/airy_sdk_points.json').read_text())
    for point in fixture['points']:
        if point['source']!=sensor+1:continue
        row=np.flatnonzero(c['rings']==point['channel'])
        if not len(row):continue
        row=int(row[0]);cols=np.flatnonzero(c['azimuth_units'][row]%36000==point['azimuth_units']%36000)
        for col in cols:
            dist[row,col]=point['range_units']*5
            expected[row,int(col)]=np.asarray(point['xyz'],np.float32)@c['T'][:3,:3].astype(np.float32).T+c['T'][:3,3].astype(np.float32)
    assert len(expected)>=8
    points,valid=frame_points(dist,sensor,ci)
    assert valid.sum()==len(expected)
    for (row,col),point in expected.items():np.testing.assert_allclose(points[row,col],point,atol=2e-6,rtol=0)
    assert (points[~valid]==0).all()
    from rk_sim.airy_geometry import RZ_M
    nominal = c['T'] @ [0., 0., RZ_M, 1.]
    assert nominal[2] == pytest.approx(.05, abs=1e-12)
    assert (np.linalg.norm(c['origins'],axis=-1)>.04).all()


@pytest.mark.parametrize('sensor',[0,1])
def test_legacy_data_retains_its_original_directions_transform_and_no_origin(sensor):
    ci=load_crop_index(geometry_id=LEGACY_GEOMETRY);c=ci[SENSORS[sensor]]
    dist=np.full((48,448),8501,np.uint16);dist[0,0]=0
    expected=c['dirs']*(dist.astype(np.float32)/1000)[...,None]
    expected=expected@c['T'][:3,:3].astype(np.float32).T+c['T'][:3,3].astype(np.float32);expected[0,0]=0
    actual,valid=frame_points(dist,sensor,ci)
    np.testing.assert_array_equal(actual,expected)
    assert not valid[0,0] and valid.sum()==dist.size-1
    if sensor==1:assert c['T'][2,3]==.04245934872732144


def test_current_data_retains_far_range_and_zero_missing_return(perception):
    dist=np.full((48,448),81915,np.uint32);dist[0,0]=0
    bg={s:np.zeros(dist.shape,np.float32) for s in (0,1)}
    x,p,valid=perception['frame_input'](dist,0,bg)
    assert valid.sum()==dist.size-1 and np.linalg.norm(p[10,224])>81.
    assert x[3,0,0]==0 and (p[0,0]==0).all()
    np.testing.assert_allclose(x[:3].transpose(1,2,0)*[10,5,2],p,atol=1e-5)


def test_legacy_current_and_unknown_chunks_cannot_be_silently_mixed(tmp_path,perception):
    old=chunk(tmp_path/'old.npz');new=chunk(tmp_path/'new.npz',current_geometry_id())
    assert chunk_geometry(old)==LEGACY_GEOMETRY
    assert dataset_geometry([new])==current_geometry_id()
    assert load_chunk(old)==[] and load_chunk(new)==[]
    with pytest.raises(ValueError,match='Mixed'):perception['configure_geometry']([old,new])
    with pytest.raises(ValueError,match='mismatch'):load_chunk(old,arrays=True,geometry_id=current_geometry_id())
    bad=chunk(tmp_path/'bad.npz','sdk_unknown')
    with pytest.raises(ValueError,match='Unknown'):perception['configure_geometry']([bad])


def test_stale_export_is_rejected_and_old_asset_cannot_be_overwritten(tmp_path):
    with np.load(ROOT/'rl/crop_index_sdk.npz') as z:fields={k:z[k] for k in z.files}
    fields['geometry_id']='sdk_stale'
    path=tmp_path/'stale.npz';np.savez(path,**fields)
    with pytest.raises(ValueError,match='mismatch'):load_crop_index(path)
    with pytest.raises(ValueError,match='historical'):save_crop_index(ROOT/'rl/crop_index.npz')


def test_previous_floor_sdk_assets_are_not_reused_as_current_geometry():
    old = hashlib.sha256(b'sdk_xyz_5mm_v1:crop48x448:uint32_mm')
    for name in ('config/airy_pattern.npz', 'config/airy_calibration.json', 'config/sim_dual_lidar_calibration.yaml'):
        old.update((ROOT/name).read_bytes())
    old_id = 'sdk_' + old.hexdigest()
    assert old_id != current_geometry_id()
    with pytest.raises(ValueError, match='stale'):
        load_crop_index(geometry_id=old_id)


def test_background_generation_and_reuse_are_bound_to_dataset_geometry(tmp_path,perception):
    (tmp_path/'rl').mkdir();perception['ROOT']=str(tmp_path)
    fn=chunk(tmp_path/'new.npz',current_geometry_id())
    bg=perception['make_bg']([fn]);path=tmp_path/'rl/bg_sdk.npz'
    assert path.exists() and not (tmp_path/'rl/bg.npz').exists()
    np.testing.assert_allclose(bg[0],8.5)
    np.testing.assert_array_equal(perception['load_bg']()[1],bg[1])
    np.savez(path,bg0=bg[0],bg1=bg[1],geometry_id=LEGACY_GEOMETRY)
    with pytest.raises(ValueError,match='Background'):perception['load_bg']()
    legacy=chunk(tmp_path/'old.npz');perception['configure_geometry']([legacy])
    np.savez(tmp_path/'rl/bg.npz',bg0=bg[0],bg1=bg[1])
    np.testing.assert_array_equal(perception['load_bg']()[0],bg[0])


def test_checkpoint_guard_accepts_plain_legacy_weights_only_for_legacy_data(perception):
    loaded=[];state={'weight':np.ones(1)}
    net=SimpleNamespace(load_state_dict=lambda s:loaded.append(s))
    perception['torch'].load=lambda *a,**kw:state
    with pytest.raises(ValueError,match='Model'):perception['load_checkpoint'](net,'legacy.pt','cpu')
    assert not loaded
    perception['GEOMETRY_ID']=LEGACY_GEOMETRY
    perception['load_checkpoint'](net,'legacy.pt','cpu');assert loaded==[state]
    sdk_id=current_geometry_id();perception['GEOMETRY_ID']=sdk_id
    perception['torch'].load=lambda *a,**kw:dict(state_dict=state,geometry_id=sdk_id)
    perception['load_checkpoint'](net,'sdk.pt','cpu');assert loaded[-1] is state


def test_optional_torch_can_load_the_new_and_legacy_checkpoint_formats(tmp_path):
    torch=pytest.importorskip('torch',reason='Optional training runtime is not installed')
    from rl import perc
    original=perc.GEOMETRY_ID
    try:
        net=torch.nn.Linear(2,1);path=tmp_path/'model.pt'
        torch.save(dict(state_dict=net.state_dict(),geometry_id=original),path)
        perc.load_checkpoint(net,path,'cpu')
        torch.save(net.state_dict(),path)
        with pytest.raises(ValueError,match='Model'):perc.load_checkpoint(net,path,'cpu')
        perc.GEOMETRY_ID=LEGACY_GEOMETRY;perc.load_checkpoint(net,path,'cpu')
    finally:perc.GEOMETRY_ID=original


def test_generator_refuses_to_overwrite_existing_seed_before_running_simulator(tmp_path,monkeypatch):
    import argparse,glob,sys
    path=tmp_path/'s0001_0000.npz';path.write_bytes(b'old dataset')
    tree=ast.parse((ROOT/'rl/gen_shots.py').read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main']
    from rk_sim.timing import AVAILABLE_PROFILES
    from rk_sim.result_paths import output_path
    ns=dict(argparse=argparse,glob=glob,os=os,AVAILABLE_PROFILES=AVAILABLE_PROFILES,output_path=output_path)
    exec(compile(tree,'production shot generator','exec'),ns)
    monkeypatch.setattr(sys,'argv',['gen_shots.py','--out',str(tmp_path),'--n','1','--seed','1'])
    with pytest.raises(FileExistsError,match='preserve'):ns['main']()
    assert path.read_bytes()==b'old dataset'


@pytest.mark.parametrize('sensor',[0,1])
def test_live_sim_and_ros_preprocessing_preserve_sdk_surface_coordinates(sensor):
    path=ROOT/'rl/live_infer.py'
    tree=ast.parse(path.read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('live_points','surface_ranges_mm')]
    ci=load_crop_index();ns=dict(np=np,CI=ci,SENSORS=SENSORS,frame_points=frame_points)
    exec(compile(tree,'production live SDK preprocessing','exec'),ns)
    distances=np.full((48,448),8505,np.uint32);distances[0,0]=0
    expected,valid=frame_points(distances,sensor,ci)
    points,mask=ns['live_points'](distances,sensor)
    np.testing.assert_array_equal(points,expected);np.testing.assert_array_equal(mask,valid)
    from rk_sim.airy_geometry import sdk_points
    c=ci[SENSORS[sensor]]
    local,_,_=sdk_points(distances.astype(float)/1000,c['azimuth_units'],c['calibration'],channels=c['rings'][:,None])
    encoded=ns['surface_ranges_mm'](local,sensor)
    np.testing.assert_array_equal(encoded,distances)
    points,mask=ns['live_points'](encoded,sensor,local)
    np.testing.assert_array_equal(mask,valid)
    np.testing.assert_allclose(points[mask],expected[mask],atol=2e-6,rtol=0)
    # An observed point's own XYZ is retained even when it differs from the nominal ray table.
    local[10,224,1]+=.001
    observed,_=ns['live_points'](encoded,sensor,local)
    target=local[10,224]@c['T'][:3,:3].astype(np.float32).T+c['T'][:3,3].astype(np.float32)
    np.testing.assert_allclose(observed[10,224],target,atol=2e-6,rtol=0)


def test_dataset_rejects_mixed_responses_even_on_same_beams(tmp_path):
    geometry = current_geometry_id()
    old = chunk(tmp_path/'old.npz', geometry)
    ray, empirical, other = [tmp_path/f'{k}.npz' for k in ('ray', 'empirical', 'other')]
    for path, response in [(ray, 'raycast'), (empirical, 'empirical_v1_a'), (other, 'empirical_v1_b')]:
        np.savez(path, geometry_id=geometry, ball_response_id=response)
    assert dataset_geometry([old, ray]) == geometry
    for fn in (old, ray, other):
        with pytest.raises(ValueError, match='Mixed ball responses'):
            dataset_geometry([fn, empirical])
