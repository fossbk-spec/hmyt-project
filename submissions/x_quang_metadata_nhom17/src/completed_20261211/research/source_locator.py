"""Find shared result folders through mounted Drive shortcuts, without old weights."""
from pathlib import Path
from collections import deque
import os

SOURCE_ID='20261211T052934Z_7661e300'
REQUIRED=('private/protocol_manifest.csv','private/final_development_scores.csv','public/dual90_threshold_decision.json')

def missing_source(path):return [name for name in REQUIRED if not (Path(path)/name).is_file()]
def valid_source(path):return not missing_source(path)

def locate(project,override=''):
    project=Path(project)
    if not project.is_dir():raise FileNotFoundError('Drive is not mounted at '+str(project)+'. Mount the account that has BOTH shortcuts.')
    if override:
        path=Path(override).expanduser()
        if not path.is_absolute():path=project/path
        missing=missing_source(path)
        if not missing:return path
        raise FileNotFoundError('SOURCE_RUN_PATH='+str(path)+'\nFolder visible: '+str(path.is_dir())+'\nMissing required saved results: '+', '.join(missing))
    candidates=[project/SOURCE_ID,project/'outputs_retrain90'/SOURCE_ID,
        project/'Hoc_may_2_0/DL_Xray/CheXchoNet/outputs_retrain90'/SOURCE_ID]
    for path in candidates:
        if valid_source(path):return path
    # pathlib.rglob does not reliably descend into symbolic directory shortcuts.
    # Follow readable mounted directory links explicitly; never modify sharing.
    queue=deque([(project,0)]);seen=set();matches=[];incomplete=[];scanned=0
    skip={'images','sample_data','.Trash-0','pretrained_cache','shards'}
    while queue and scanned<3000:
        path,depth=queue.popleft()
        try:
            canonical=str(path.resolve())
            if canonical in seen:continue
            seen.add(canonical);scanned+=1
            if valid_source(path):matches.append(path);continue
            if (path/'private/protocol_manifest.csv').is_file():incomplete.append((path,missing_source(path)))
            if depth>=8:continue
            with os.scandir(path) as entries:
                for entry in entries:
                    if entry.name in skip or entry.name.startswith('.'):continue
                    if entry.is_dir(follow_symlinks=True):queue.append((Path(entry.path),depth+1))
        except (OSError,RuntimeError):continue
    if len(matches)==1:return matches[0]
    if len(matches)>1:raise FileNotFoundError('Multiple completed sources visible. Set SOURCE_RUN_PATH using Colab Files > Copy path:\n'+'\n'.join(map(str,matches)))
    if incomplete:
        detail='\n'.join(str(path)+' : missing '+', '.join(missing) for path,missing in incomplete[:5])
        raise FileNotFoundError('A source manifest is visible, but saved baseline results are incomplete:\n'+detail+'\nShare/add a shortcut to the WHOLE original run folder, not only its private/ subfolder. No old image weights are required.')
    raise FileNotFoundError('Mounted Drive cannot see the completed run '+SOURCE_ID+'.\n'
        'This does not by itself prove permission was denied: the shortcut may be absent, the wrong account mounted, or the folder nested too deeply.\n'
        'In Colab Files, open drive > MyDrive. Refresh. Open the shared run folder; right-click it > Copy path; paste into SOURCE_RUN_PATH in section 1.\n'
        'If it is absent, add its shortcut to My Drive of the SAME account used by this Colab runtime, then remount Drive.\n'
        'Required results: '+', '.join(REQUIRED)+'\nOld EfficientNet best.pt is NOT required for this research notebook.')

def dataset_location(project,override=''):
    if not override:return Path(project)
    path=Path(override).expanduser()
    if not path.is_absolute():path=Path(project)/path
    if not path.exists():raise FileNotFoundError('DATASET_PATH is not visible: '+str(path))
    if path.is_file() and path.suffix.lower()!='.zip':raise ValueError('DATASET_PATH must be the official ZIP or extracted dataset folder')
    return path
