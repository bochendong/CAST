import copy
import json
import pytest
from mosa import protocol, raw1
from mosa.evaluation import score


def row():
    return dict(condition_id='example-1', task_mode='de_novo', messages=[
        dict(role='system', content=protocol.SYSTEM),
        dict(role='user', content=json.dumps(dict(source='<EMPTY>', conditions=[
            dict(property='MW', goal=dict(around=46.07)), dict(property='HBD', goal=dict(around=1))])))])


def test_strict_response_and_invalid_denominator():
    rows = [row(), {**row(), 'condition_id': 'example-2'}]
    predictions = [dict(condition_id='example-1', task_mode='de_novo', raw=protocol.response('CCO', 'de_novo')),
                   dict(condition_id='example-2', task_mode='de_novo', raw='Here is a molecule: CCO')]
    records, summary = score(rows, predictions)
    assert summary['modes']['de_novo']['n'] == 2
    assert summary['modes']['de_novo']['strict'] == 1
    assert summary['modes']['de_novo']['strict_rate'] == .5
    assert not protocol.parse_response(protocol.response('CCO', 'edit'), 'de_novo')['valid']


def test_prediction_ids_are_complete_and_unique():
    rows = [row(), {**row(), 'condition_id': 'example-2'}]
    with pytest.raises(ValueError):
        raw1.require_exact_requests([row(), row()], rows)
    with pytest.raises(ValueError):
        raw1.require_exact_requests([row()], rows)


def test_scores_never_read_assistant_target():
    a = row()
    b = copy.deepcopy(a)
    b['messages'].append(dict(role='assistant', content=protocol.response('CCCCCCCC', 'de_novo')))
    predictions = [dict(condition_id='example-1', task_mode='de_novo', raw=protocol.response('CCO', 'de_novo'))]
    assert score([a], predictions) == score([b], predictions)


def test_sampling_contract_rejects_relabeling():
    sampling = raw1.sampling_manifest()
    assert sampling['batch_size'] == 8 and sampling['top_k'] == 50
    sampling['temperature'] = 0
    with pytest.raises(ValueError):
        raw1.require_sampling(sampling)
