# adaptivetopp-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế loại bỏ
KV cache kiểu **Adaptive Top-p**: mỗi layer tự đặt mục tiêu khối lượng
attention tích lũy từ thống kê lúc prefill (độ tập trung + độ ổn định với
layer kề), giữ token tới mục tiêu đó dưới một trần dung lượng cứng mỗi
layer — kích thước cache giữ lại là đầu ra phụ thuộc đầu vào, không phải
ngân sách cố định.

Lấy cảm hứng từ abstract arXiv:2612.38937 (Baron, Shachar, Rozenberg,
Zilberstein, Geifman, "Beyond Fixed Budgets: Efficient KV Cache Eviction
via Adaptive Top-p (ATP)", nộp 23/12/2026). Chỉ đọc abstract nên thống kê
tập trung/ổn định và ánh xạ mục tiêu ở đây là định nghĩa riêng của lab,
không phải của bài báo; số liệu RULER/LongBench của tác giả không được tái
lập. Khẳng định của tác giả: dưới trần 50% KV cache, ATP giữ ~25% cache
đầy đủ, tốn 0,25 điểm accuracy RULER 128K trên Qwen3-30B-A3B.

## Mô hình

- Attention mỗi layer: vector xác suất hữu tỉ trên `n` token.
- Độ tập trung: `1 - effective_support/n` với
  `effective_support = 1/Σ p_i²` (Herfindahl chuẩn hoá theo khoảng giá trị
  nén mọi profile thực tế vào [0; 0,1] tại n=64 nên không dùng).
- Bất ổn định: khoảng cách total variation tới layer trước (theo token).
- Mục tiêu lab: `p_l = 3/5 + (3/10)(1 - tập trung) + (1/10)·bất ổn định`,
  kẹp [0,1]; giữ tiền tố khối lượng lớn nhất nhỏ nhất đạt `p_l`, cắt tại
  trần cứng.
- Đối chứng: ngân sách cố định (top-B mọi layer), top-p cố định, oracle
  (tiền tố nhỏ nhất đạt khối lượng τ=9/10, không trần), và phân bổ tham
  lam theo khối lượng biên trên tổng ngân sách token (tối ưu exact cho
  khối lượng trung bình, kiểm chứng brute-force ở quy mô nhỏ).

## Phát hiện chính (benchmark 10 bảng, ~19 giây)

- **Hướng của số hạng tập trung quyết định thắng thua.** Ánh xạ mặc định
  (layer khuếch tán phải giữ nhiều khối lượng hơn) giữ 27,9% cache, khối
  lượng 0,7129, chỉ 8,3% layer đạt τ=0,9. Đảo hướng (layer tập trung giữ
  mục tiêu cao hơn — tiêu ở nơi khối lượng rẻ) giữ 38,9%, khối lượng
  0,7905, 47,9% đạt τ, gần bằng ngân sách cố định 50% (0,7948) mà giữ ít
  hơn 11 điểm phần trăm. Top-p phẳng 0,9 ở giữa: 32,8% / 0,7705 / 47,9%.
- **Ở cùng tổng bộ nhớ, heuristic mục tiêu thua cả top-p cố định tốt nhất
  lẫn phân bổ tham lam.** Tổng 857 token (48 layer × 64, trần 32): adaptive
  mặc định khối lượng 0,7129 (đạt τ 8,3%), top-p cố định tốt nhất
  p=147/200 cùng tổng cho 0,7200 (10,4%), tham lam khối lượng biên cho
  0,7518 (31,2%). Thích ứng theo mục tiêu khối lượng không tự nó tối ưu
  phân bổ; nó chỉ đổi điểm vận hành.
- **Bộ nhớ không cấp phát là thật nhưng phải trả giá khối lượng.** Trần
  50%: adaptive giữ 27,9%, để trống 22,1 điểm phần trăm trần — cùng bậc
  "~25% dưới trần 50%" của abstract — nhưng khối lượng giữ 0,7129 so
  0,7948 của ngân sách cố định; trần càng lỏng phần trống càng lớn
  (trần 48/64: trống 36,2 điểm) trong khi tỉ lệ đạt τ đứng yên 8,3% vì
  mục tiêu không đổi theo trần.
- **Layer tệ nhất không được cứu bởi thích ứng.** Khối lượng layer thấp
  nhất là 0,5077 dưới cả ba chính sách: đó là layer khuếch tán nhất, chạm
  trần ở mọi chính sách. Thích ứng chỉ phân bổ lại phần dưới trần.
- **Stack đồng nhất: thích ứng không có gì để khai thác.** Bốn mức tập
  trung đồng nhất, adaptive so top-p cố định cùng tổng bộ nhớ: thắng sát
  nút hai mức (0,8249 so 0,8244; 0,6870 so 0,6858), thua một mức (0,7994
  so 0,8092), hoà mức khuếch tán nhất (cả hai chạm trần, 0,5277).
- **Tín hiệu ổn định bị đánh lừa bởi hoán vị token.** 16 layer cùng profile
  đã sắp xếp nhưng hoán vị token ngẫu nhiên: TV kề trung bình 0,8547 dù
  nhu cầu giữ token hệt nhau. Trọng số ổn định 1/10 chưa đổi kết quả
  (giữ 6,2%), 3/10 đẩy giữ lên 13,5% và khối lượng 0,7744 → 0,8852 —
  chi thêm gấp đôi cho một tín hiệu không mang thông tin nhu cầu.
- **Attention sink bóp méo tín hiệu tập trung.** Sink chiếm 1/2 khối lượng
  làm độ tập trung nhảy 0,784 → 0,942, mục tiêu hạ 0,665 → 0,617, chỉ giữ
  3 token (khối lượng 0,6586) trong khi oracle τ=0,9 cần 26 token: một
  token sink nặng khiến layer trông "dễ" hơn thực chất phần còn lại.
- **Census 84 profile (n=6, trọng số ≤ 4): trần 3 cắn cả 84/84** vì mục
  tiêu tối thiểu 0,6 vượt khối lượng top-3 của mọi profile; vượt mục tiêu
  do token rời rạc trung bình 0,0620, tối đa 0,1278 (luôn nhỏ hơn khối
  lượng token biên — bất biến kiểm trong test).
- **Kích thước giữ lại dao động theo prompt**: 20 stack dị thể tổng giữ
  806–918/1536 trần; stack đồng nhất c=0,6 dao động 228–367 — cấp phát
  theo trần vẫn phải dự phòng đỉnh, phần trống trung bình không dùng
  được cho prompt tệ nhất.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 10 bảng
```

## English summary

Exact rational toy formalisation of Adaptive Top-p KV cache eviction
(arXiv:2612.38937, abstract only; statistics and target mapping are the
lab's own). Per-layer cumulative-mass targets are set from concentration
(1 − effective support/n) and adjacent-layer instability (TV distance),
retained under a hard per-layer cap. Findings: the direction of the
concentration term decides success (diffuse-more: 27.9% kept, mass
0.7129, 8.3% of layers at τ=0.9; spiky-more: 38.9%, 0.7905, 47.9%, near
the 50% fixed budget's 0.7948); at equal total memory the target heuristic
loses to the best fixed top-p (0.7200) and to exact greedy marginal-mass
allocation (0.7518); unallocated memory under a 50% cap is 22.1 points but
costs mass; the worst (cap-bound diffuse) layer is identical under every
policy; token permutation fools the stability signal (TV 0.85 on identical
profiles); an attention sink inflates concentration and starves retention
(3 tokens kept vs oracle 26). 22 tests, 10 benchmark tables, stdlib only.

MIT License. Tác giả: Ly Ly.
