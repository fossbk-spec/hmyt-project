"""Verify public aggregates and optionally private patient separation; never print IDs."""
import argparse,csv,hashlib,json,os,uuid
from datetime import datetime, timezone
from pathlib import Path
from itertools import combinations

ROOT=Path(__file__).absolute().parents[1]

def require(condition, message):
    """Keep validation active under Python optimization (-O/-OO)."""
    if not condition:
        raise ValueError(message)



def validate_manifest(path, split):
    """Validate private keys and the exact declared roles without logging identifiers."""
    expected = {item['role']: item for item in split}
    require(len(expected) == len(split), 'Duplicate role in split summary')
    groups, counts, keys = {}, {}, set()
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        require(all(isinstance(name, str) and name.strip() and name == name.strip() for name in headers),
                'Invalid manifest header')
        require(len(headers) == len(set(headers)), 'Duplicate manifest columns')
        required = {'patient_id', 'role', 'cxr_filename'}
        require(required.issubset(reader.fieldnames or []), 'Missing manifest columns')
        for row in reader:
            require(None not in row, 'Malformed manifest row')
            patient, role, filename = (row.get(name) for name in ('patient_id', 'role', 'cxr_filename'))
            require(all(value is not None and value.strip() for value in (patient, role, filename)),
                    'Empty manifest key or role')
            require(role in expected, 'Unexpected manifest role')
            require(all(value == value.strip() for value in (patient, role, filename)),
                    'Manifest keys contain surrounding whitespace')
            key = (patient, filename)
            require(key not in keys, 'Duplicate examination key')
            keys.add(key)
            groups.setdefault(role, set()).add(patient)
            counts[role] = counts.get(role, 0) + 1
    require(set(groups) == set(expected), 'Missing manifest role')
    for left, right in combinations(groups, 2):
        require(groups[left].isdisjoint(groups[right]), 'Patient-role overlap')
    for role, item in expected.items():
        require(len(groups[role]) == item['patients'], 'Patient count differs from split summary')
        require(counts[role] == item['images'], 'Image count differs from split summary')
    return keys


def write_receipt(path, data):
    """Replace an explicitly selected receipt atomically; never log private keys."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(data, indent=2), encoding='utf8')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def check_receipt_destination(args):
    if args.receipt is None:
        return
    protected = [
        Path(__file__),
        ROOT/'results/kt3/preparation_receipt.json',
        ROOT/'report/bai_kiem_tra/kiem_tra_lan_1.pdf',
        ROOT/'report/bai_kiem_tra/kiem_tra_lan_2.md',
        ROOT/'results/completed_20261211/chexpert_multitask/public/research_decision.json',
        ROOT/'results/completed_20261211/retrain90/public/split_summary.json',
        ROOT/'docs/data_access/checksums_current.json',
    ]
    protected.extend(path for path in (args.manifest, args.metadata) if path is not None)
    require(args.receipt.resolve() not in {path.resolve() for path in protected},
            'Receipt destination overlaps an input file')


def validate(args):
    def read(rel):return json.loads((ROOT/rel).read_text(encoding='utf8'))
    provenance=read('results/kt3/preparation_receipt.json')
    kt2=ROOT/'report/bai_kiem_tra/kiem_tra_lan_2.md'
    require(hashlib.sha256(kt2.read_bytes()).hexdigest()==provenance['kt2_file_sha256'], 'KT2 differs from committed source')
    kt1=ROOT/'report/bai_kiem_tra/kiem_tra_lan_1.pdf'
    require(hashlib.sha256(kt1.read_bytes()).hexdigest()==provenance['kt1_file_sha256'], 'KT1 differs from confirmed PDF')
    decision=read('results/completed_20261211/chexpert_multitask/public/research_decision.json')
    out={'scope':'Arithmetic and source-file identity; not new training, inference, independent evaluation or calibration CI','kt1_identity':True,'kt2_identity':True}
    for name in ['original','candidate_threshold_result']:
        m=decision[name];tp,fn,fp,tn=[m[k] for k in ['tp','fn','fp','tn']]
        require(tp+fn==285 and fp+tn==1927 and tp+fn+fp+tn==2212, 'Aggregate verification failed')
        require(abs(m['fnr']-fn/(tp+fn))<1e-12, 'Aggregate verification failed')
        require(abs(m['fpr']-fp/(fp+tn))<1e-12, 'Aggregate verification failed')
        require(abs(m['precision']-tp/(tp+fp))<1e-12, 'Aggregate verification failed')
        require(m['target_met']==(5*fn<tp+fn and 5*fp<fp+tn), 'Aggregate verification failed')
        out[name]={'images':2212,'f1':2*tp/(2*tp+fp+fn),'f2':5*tp/(5*tp+fp+4*fn),'fnr':fn/(tp+fn),'fpr':fp/(fp+tn)}
    require(decision['selected_before_threshold']=='original_locked', 'Aggregate verification failed')
    split=read('results/completed_20261211/retrain90/public/split_summary.json')
    require(sum(x['images'] for x in split)==71589, 'Aggregate verification failed')
    require(sum(x['patients'] for x in split)==24689, 'Aggregate verification failed')
    require(sum(x['positive_images'] for x in split)==9861, 'Aggregate verification failed')
    out['split_totals']={'images':71589,'patients':24689,'positive_images':9861}
    if args.manifest:
        keys=validate_manifest(args.manifest, split)
        out['private_manifest_pairwise_disjoint']=True
        out['private_manifest_rows']=len(keys)
        out['private_manifest_sha256']=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if args.metadata:
        observed=hashlib.sha256(args.metadata.read_bytes()).hexdigest()
        require(observed==read('docs/data_access/checksums_current.json')['metadata_sha256'], 'Aggregate verification failed')
        out['metadata_sha256_matches']=True
    out['status']='PASSED'
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--metadata',type=Path)
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    check_receipt_destination(args)
    run = {'run_id': uuid.uuid4().hex,
           'started_at_utc': datetime.now(timezone.utc).isoformat()}
    write_receipt(args.receipt, {**run, 'status': 'RUNNING'})
    try:
        out = {**validate(args), **run}
        write_receipt(args.receipt, out)
    except Exception as error:
        write_receipt(args.receipt, {**run, 'status': 'FAILED',
                                     'error_type': type(error).__name__})
        raise
    print(json.dumps(out, indent=2))


if __name__=='__main__':main()
