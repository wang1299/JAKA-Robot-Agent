import json
from jaka_robot.scene_graph.boxfusion.remote import retain_incomplete, replay_limits, tune_archive


def test_replay_budget():
    assert replay_limits(471,False)==(3600,1800)
    assert replay_limits(234,True)==(7020,3510)
    for n in [1,8,76,120,121,234,471,1500]:
        play,drain=replay_limits(n,True)
        assert play+drain+600<=max(7500,45*n+2400)


def test_do_not_drop_repair():
    for rounds in [0,3]:
        config=dict(detection=dict(open_world={}),scene_graph=dict(
            description_max_attempts=3,final_description_retry_rounds=rounds))
        tune_archive(config)
        scene=config['scene_graph']
        assert scene['description_max_attempts']==(1 if rounds else 3)
        assert scene['final_description_retry_rounds']==rounds


def test_diagnostic_archive(tmp_path):
    b=tmp_path/'20261201-100000-abc123'
    b.mkdir()
    t=tmp_path/'.engine-test'
    (t/'batch').mkdir(parents=True)
    (t/'published').mkdir()
    (t/'published'/'zmq_scene_graph.json').write_bytes(b'{}')
    (t/'DONE.json').write_bytes(b'{}')
    info=t/'batch'/'workbench_input.json'
    info.write_text(json.dumps(dict(batch_id='../bad')))
    retain_incomplete(t.resolve())
    assert not list(b.iterdir())
    info.write_text(json.dumps(dict(batch_id=b.name)))
    retain_incomplete(t.resolve())
    retain_incomplete(t.resolve())
    assert len(list(b.glob("incomplete-*/zmq_scene_graph.json")))==2
    assert not list(b.rglob("DONE.json"))
