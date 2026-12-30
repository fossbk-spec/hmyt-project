"""
Chạy giao thức 'official_disjoint' = split chính thức nhưng bỏ khỏi TRAIN mọi chu kỳ của các bệnh nhân
cũng có mặt trong TEST (bệnh nhân 156 và 218). Dùng đúng icbhi_train.py hiện có (không sửa file đó,
nên số dòng trong báo cáo không đổi).

Cách dùng (cùng tham số với icbhi_train.py, cùng --out để dùng lại cache đặc trưng và gộp vào results.csv):
  !python run_official_disjoint.py --data <DATA_DIR> --out runs_team06_v2 --models logreg,svm,rf,cnn,crnn --protocols official_disjoint
Sau đó so sánh dòng fold=official và fold=official_disjoint trong results.csv (cùng tag, cùng mô hình).
Lưu ý: cnn/crnn chạy GPU không tái lập hoàn toàn (lệch tới ~6 điểm giữa các lần chạy) nên chênh lệch
vài điểm của deep model không kết luận được; các mô hình classical thì xác định.
"""
import numpy as np
import icbhi_train as it

_orig = it.make_folds


def make_folds(df, protocol):
    if protocol != "official_disjoint":
        return _orig(df, protocol)
    if df.split.isna().all():
        print("[BỎ QUA] 'official_disjoint': chưa có file split chính thức.")
        return []
    te = np.where(df.split == "test")[0]
    test_pat = set(df.patient_id.iloc[te])
    is_train = (df.split == "train")
    overlap = is_train & df.patient_id.isin(test_pat)
    tr = np.where(is_train & ~overlap)[0]
    print(f"[official_disjoint] bệnh nhân chung train/test: {sorted(set(df.patient_id[overlap]))}; "
          f"bỏ {int(overlap.sum())} chu kỳ khỏi train -> train={len(tr)}, test={len(te)}")
    it.assert_patient_disjoint(df.patient_id.iloc[tr], df.patient_id.iloc[te], "official_disjoint train/test")
    return [("official_disjoint", tr, te, int(overlap.sum()))]


it.make_folds = make_folds

if __name__ == "__main__":
    it.main()
