### results_slo_aug_augreg2_in21k_ft_in1k_n05_e20_s012.zip  (runs/slo_aug_augreg2_in21k_ft_in1k_n05_e20_s012/args.json)
- khóa vá có trong args.json: ['no_aug', 'norm_half']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --norm_half --amp --thr_strategy youden --target_sens 0.9 --seeds 0 1 2 --out /kaggle/working/runs/slo_aug_augreg2_in21k_ft_in1k_n05_e20_s012
```

### results_slo_aug_augreg2_in21k_ft_in1k_n05_e20_s34.zip  (runs/slo_aug_augreg2_in21k_ft_in1k_n05_e20_s34/args.json)
- khóa vá có trong args.json: ['no_aug', 'norm_half']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --norm_half --amp --thr_strategy youden --target_sens 0.9 --seeds 3 4 --out /kaggle/working/runs/slo_aug_augreg2_in21k_ft_in1k_n05_e20_s34
```

### results_slo_aug_mae_e20_s012.zip  (runs/slo_aug_mae_e20_s012/args.json)
- khóa vá có trong args.json: ['no_aug']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.mae --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --amp --thr_strategy youden --target_sens 0.9 --seeds 0 1 2 --out /kaggle/working/runs/slo_aug_mae_e20_s012
```

### results_slo_aug_mae_e20_s012_1.zip  (runs/slo_aug_mae_e20_s012/args.json)
- khóa vá có trong args.json: ['no_aug']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.mae --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --amp --thr_strategy youden --target_sens 0.9 --seeds 0 1 2 --out /kaggle/working/runs/slo_aug_mae_e20_s012
```

### results_slo_aug_mae_e20_s34.zip  (runs/slo_aug_mae_e20_s34/args.json)
- khóa vá có trong args.json: ['no_aug', 'norm_half']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.mae --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --amp --thr_strategy youden --target_sens 0.9 --seeds 3 4 --out /kaggle/working/runs/slo_aug_mae_e20_s34
```

### results_slo_imagenet_e20_s0.zip  (runs/slo_imagenet_e20_s0/args.json)
- khóa vá có trong args.json: không (train.py chưa vá)
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --amp --thr_strategy youden --target_sens 0.9 --seeds 0 --out /kaggle/working/runs/slo_imagenet_e20_s0
```

### results_slo_imagenet_e20_s12.zip  (runs/slo_imagenet_e20_s12/args.json)
- khóa vá có trong args.json: không (train.py chưa vá)
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --amp --thr_strategy youden --target_sens 0.9 --seeds 1 2 --out /kaggle/working/runs/slo_imagenet_e20_s12
```

### results_slo_noaug_augreg2_in21k_ft_in1k_e20_s012.zip  (runs/slo_noaug_augreg2_in21k_ft_in1k_e20_s012/args.json)
- khóa vá có trong args.json: ['no_aug']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --amp --thr_strategy youden --target_sens 0.9 --seeds 0 1 2 --no_aug --out /kaggle/working/runs/slo_noaug_augreg2_in21k_ft_in1k_e20_s012
```

### results_slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s012.zip  (runs/slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s012/args.json)
- khóa vá có trong args.json: ['no_aug', 'norm_half']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --norm_half --amp --thr_strategy youden --target_sens 0.9 --seeds 0 1 2 --no_aug --out /kaggle/working/runs/slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s012
```

### results_slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s34.zip  (runs/slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s34/args.json)
- khóa vá có trong args.json: ['no_aug', 'norm_half']
```
python train.py --task fairvision --root /kaggle/working --oct_key oct_bscans --label_key dr_subtype --attrs race,male,hispanic --slice_axis 0 --slo_key slo_fundus --cache /kaggle/input/datasets/minhhoanggia/fairvision-dr-cache/slo_224 --depth 64 --k_slices 7 --path_col Path --label_col Disease --patient_col Eye_ID --eye_col Eye_ID --week_col Week --mode slo --arch timm:vit_base_patch16_224.augreg2_in21k_ft_in1k --pretrained --pool mean --dropout 0.0 --size 224 --epochs 20 --bs 64 --lr 0.000125 --wd 0.01 --balance none --loss ce --fis_c 0.5 --fair_attr race --drop_path 0.1 --layer_decay 0.55 --warmup_epochs 2.0 --imagenet_norm --norm_half --amp --thr_strategy youden --target_sens 0.9 --seeds 3 4 --no_aug --out /kaggle/working/runs/slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s34
```

