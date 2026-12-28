# Bài kiểm tra — nhom03 — iqa_fundus

Thư mục chứa bản mềm của 3 bài kiểm tra (ET4248). File chỉ ghi MSSV, không ghi họ tên.

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA / link gốc | Ghi chú (che tên, định dạng…) |
|---|---|---|---|---|---|
| KT1 | `kiem_tra_lan_1.pdf` | 15/10/2026 (ngày tạo trên Drive) | Google Drive của nhóm, thư mục `03 Report, Slide` | https://docs.google.com/document/d/1tfTYoxJ9meTluubZHKN-MWf3PobiHmKIIddVnibzc3I | **Đây là bài kiểm tra tự luận (90 phút) của 20233761, viết đúng đề tài của nhóm, không phải báo cáo IEEE `.docx` Take-Home Lab 1 mà đề KT3 nêu.** Nhóm ghi rõ để thầy tiện đối chiếu. Nội dung không sửa, trong file không có họ tên; chỉ đổi tiêu đề metadata của PDF vì có họ tên |
| KT2 | `kiem_tra_lan_2.md` | 09/11/2026 | Fork `huyismyname/hmyt-project`, nhánh `gd5-proposed-model`, file `submissions/N03_iqa_eyeq/report/kiem_tra_lan_2.md` | `1302f3ca7cefcf7f886bf1dd7798a007e076d831` (file được thêm ở `b51568e1d74c159a9ee11c063018716b790e5945`, không đổi đến `1302f3ca`) | **Chép nguyên byte từ một fork khác**, xem bên dưới. sha256 `4d5061b6c9afca85de9646b80aceb60d6aa02c2d4f6fe0843f6e5b9e2b45bb38`, 15,608 byte |
| KT3 | `kiem_tra_lan_3.md` | 28/12/2026 | Fork `kmyquachnguyen219-source/hmyt-project`, nhánh `submit/iqa_eyeq-nhom03` | SHA ghi trong comment ở issue #47 | Có thêm `dmp.json` (phần thưởng maDMP) |

## Vì sao KT2 không chuyển bằng `git mv`

KT2 được commit trên **fork khác** (`huyismyname/hmyt-project`) và trong **thư mục khác** (`N03_iqa_eyeq`). Bài nộp cuối kỳ nằm ở fork `kmyquachnguyen219-source/hmyt-project`, thư mục `iqa_eyeq_nhom03`, được tạo ngày 13/12 cho PR cuối #42. `git mv` không chuyển được file giữa hai repo. Vì vậy file được chép nguyên byte từ commit đã nộp. Lệnh `git diff` trong đề (§3.2) được thay bằng phép so checksum dưới đây. Lệnh phải in ra cùng một hash hai lần:

```bash
git clone -q -b gd5-proposed-model https://github.com/huyismyname/hmyt-project kt2src
git -C kt2src show 1302f3ca7cefcf7f886bf1dd7798a007e076d831:submissions/N03_iqa_eyeq/report/kiem_tra_lan_2.md | sha256sum
sha256sum submissions/iqa_eyeq_nhom03/report/bai_kiem_tra/kiem_tra_lan_2.md
# cả hai: 4d5061b6c9afca85de9646b80aceb60d6aa02c2d4f6fe0843f6e5b9e2b45bb38
```

Hoặc so trực tiếp, lệnh này không in gì nếu hai file giống nhau:

```bash
git -C kt2src show 1302f3ca:submissions/N03_iqa_eyeq/report/kiem_tra_lan_2.md \
  | diff - submissions/iqa_eyeq_nhom03/report/bai_kiem_tra/kiem_tra_lan_2.md
```

Lưu ý: bản KT2 đã chia sẻ trên Drive và trong nhóm sau ngày 09/11 là **bản đã sửa** (18,467 byte, thêm mục E5 với τ = 0.30/0.40). Bản đó **không phải** bản tính điểm, nên không đưa vào đây. Mọi đính chính so với KT2 nằm ở Phần 0.2 của KT3.

## Kiểm tra `dmp.json`

`dmp.json` theo RDA DMP Common Standard, JSON Schema v1.3 (`RDA-DMP-Common/RDA-DMP-Common-Standard`, commit `76452a5442d6205853132addf4767b5355d2fba0`, file `examples/JSON/JSON-schema/1.3/maDMP-schema-1.3.json`). Lệnh kiểm tra, phải in `VALID`:

```bash
git clone -q --depth 1 https://github.com/RDA-DMP-Common/RDA-DMP-Common-Standard rda
pip install "jsonschema[format]==4.26.0"
python - <<'EOF'
import json, jsonschema
schema = json.load(open('rda/examples/JSON/JSON-schema/1.3/maDMP-schema-1.3.json'))
doc = json.load(open('submissions/iqa_eyeq_nhom03/report/bai_kiem_tra/dmp.json'))
jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(doc)
print('VALID')
EOF
```
