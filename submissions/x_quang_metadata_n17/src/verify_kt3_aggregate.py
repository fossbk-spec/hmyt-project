"""Verify public aggregates and optionally private patient separation; never print IDs."""
import argparse,csv,hashlib,json
from pathlib import Path
from itertools import combinations

ROOT=Path(__file__).absolute().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--metadata',type=Path)
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    def read(rel):return json.loads((ROOT/rel).read_text(encoding='utf8'))
    provenance=read('results/kt3/preparation_receipt.json')
    kt2=ROOT/'report/bai_kiem_tra/kiem_tra_lan_2.md'
    assert hashlib.sha256(kt2.read_bytes()).hexdigest()==provenance['kt2_file_sha256'],'KT2 differs from committed source'
    kt1=ROOT/'report/bai_kiem_tra/kiem_tra_lan_1.pdf'
    assert hashlib.sha256(kt1.read_bytes()).hexdigest()==provenance['kt1_file_sha256'],'KT1 differs from confirmed PDF'
    decision=read('results/completed_20261211/chexpert_multitask/public/research_decision.json')
    out={'scope':'Arithmetic and source-file identity; not new training, inference, independent evaluation or calibration CI','kt1_identity':True,'kt2_identity':True}
    for name in ['original','candidate_threshold_result']:
        m=decision[name];tp,fn,fp,tn=[m[k] for k in ['tp','fn','fp','tn']]
        assert tp+fn==285 and fp+tn==1927 and tp+fn+fp+tn==2212
        assert abs(m['fnr']-fn/(tp+fn))<1e-12
        assert abs(m['fpr']-fp/(fp+tn))<1e-12
        assert abs(m['precision']-tp/(tp+fp))<1e-12
        assert m['target_met']==(5*fn<tp+fn and 5*fp<fp+tn)
        out[name]={'images':2212,'f1':2*tp/(2*tp+fp+fn),'f2':5*tp/(5*tp+fp+4*fn),'fnr':fn/(tp+fn),'fpr':fp/(fp+tn)}
    assert decision['selected_before_threshold']=='original_locked'
    split=read('results/completed_20261211/retrain90/public/split_summary.json')
    assert sum(x['images'] for x in split)==71589
    assert sum(x['patients'] for x in split)==24689
    assert sum(x['positive_images'] for x in split)==9861
    out['split_totals']={'images':71589,'patients':24689,'positive_images':9861}
    if args.manifest:
        groups={};counts={};keys=set()
        with args.manifest.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                patient=row['patient_id'];role=row['role'];key=(patient,row['cxr_filename'])
                assert key not in keys,'Duplicate examination key'
                keys.add(key);groups.setdefault(role,set()).add(patient);counts[role]=counts.get(role,0)+1
        for left,right in combinations(groups,2):
            assert groups[left].isdisjoint(groups[right]),'Patient-role overlap'
        for item in split:
            assert len(groups[item['role']])==item['patients']
            assert counts[item['role']]==item['images']
        out['private_manifest_pairwise_disjoint']=True
        out['private_manifest_rows']=len(keys)
        out['private_manifest_sha256']=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if args.metadata:
        observed=hashlib.sha256(args.metadata.read_bytes()).hexdigest()
        assert observed==read('docs/data_access/checksums_current.json')['metadata_sha256']
        out['metadata_sha256_matches']=True
    out['status']='PASSED'
    if args.receipt:args.receipt.parent.mkdir(parents=True,exist_ok=True);args.receipt.write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
