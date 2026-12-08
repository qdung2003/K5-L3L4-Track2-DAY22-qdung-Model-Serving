# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Quang Dũng · Máy: laptop Intel Core i7-1255U (2 nhân P + 8 nhân E, 12 luồng), 16 GB RAM, chỉ có GPU tích hợp Intel UHD (không dùng), Windows 11, cắm sạc · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), bản build CPU x64 cho Windows, mặc định 10 luồng
Model: Qwen3-1.7B (tier 8gb của README; đề dùng Qwen3-8B, xem "Giới hạn") · Ngày đo: 08/12/2026

## Khuyến nghị

**Trên laptop này, không cấu hình nào vừa qua gate vừa giữ được SLO đã ghi trước (TTFT p95 ≤ 2 s, ITL ≤ 100 ms): không có knee, goodput 0 ở mọi mức tải đã đo (0,04–0,14 req/s), kể cả khi chỉ có một request.** Không nên dùng máy này để phục vụ Trợ lý Vận hành thật. Nếu buộc phải chạy (dev, demo), dùng llama.cpp b12977 với **Qwen3-1.7B-Q8_0** (qua gate: KLD 0,0024, 96,7 % trùng top-1, 22/30 câu tiếng Việt), `-np 4`, prompt bố cục A (khối cố định ở đầu). Cấu hình này cho p95 TTFT 5,1–7,3 s tới 0,14 req/s, đổi lại ITL p50 200–390 ms. **Không** chuyển sang Q4_K_M để lấy tốc độ (decode 13,0 so với 8,8 t/s, prefill 88,7 so với 40,3 t/s): Q4_K_M trượt gate cả cửa 1 lẫn cửa 3. Muốn đạt SLO cần phần cứng decode ≥ 10 token/s mỗi luồng ở context 3k, tức nhanh hơn máy này ít nhất ~1,5 lần ở decode và ở prefill đoạn đuôi (một request một mình đã có TTFT ~2,9 s, ITL ~150 ms).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0 (qua gate) | `results/quant.json` |
| Số slot (-np) | 4 (p95 TTFT thấp nhất ở mọi mức, nhưng vẫn vỡ SLO) | `results/sweep.json` |
| Knee dưới SLO (req/s) | không có: mọi mức đã đo (0,04–0,14 req/s) đều vỡ SLO ở cả `-np` 1, 2, 4 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức: bytes/token = 2 (K và V) × layers × kv_heads × head_dim × số byte mỗi phần tử. Tính từ `config.json` cho cả 5 config:

| Config | layers × kv_heads × head_dim | B/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|
| Qwen3-0.6B, Qwen3-1.7B | 28 × 8 × 128 | 114.688 | 448 |
| Qwen3-4B, Qwen3-8B | 36 × 8 × 128 | 147.456 | 576 |
| Qwen3-14B | 40 × 8 × 128 | 163.840 | 640 |

0.6B và 1.7B tốn KV mỗi token như nhau: 1.7B rộng hơn ở MLP và hidden size, nhưng số layer, số KV head (GQA, 8 head) và head_dim giống hệt.

Đối chiếu với `llama-server -v` chạy Qwen3-1.7B-Q4_K_M ở `-c 4096` (dòng `llama_kv_cache: size = …`, lấy dòng thứ hai vì dòng đầu là lượt thử "fit" 0,00 MiB): f16 tính **448,00** MiB, server báo 448,00 MiB; KV q8_0 (34 byte cho mỗi block 32 phần tử) 238,00 / 238,00; q4_0 (18 byte / 32) 126,00 / 126,00. Lệch **0,00 %** ở cả ba. Qwen3 là attention chuẩn, không có sliding window hay layer tuyến tính, và llama.cpp cấp phát đúng 4096 cell × 28 layer, không làm tròn hay thêm đệm, nên công thức đúng nguyên. Bộ nhớ KV không phụ thuộc bản quant của trọng số: đo trên Q4_K_M nhưng con số giống hệt cho Q8_0.

## 2 · Thứ tự prompt

**Dự đoán, ghi lúc 17:01 ngày 08/12/2026, trước khi chạy model nào:** A chỉ phải tính lại đoạn giờ + câu hỏi ở cuối (vài chục token, cache_n ≈ 3.000), TTFT dưới 1 s. B đổi token giờ ngay ở đầu nên mỗi lượt prefill lại cả ~3.000 token: trên CPU i7-1255U với 1.7B chúng tôi đoán prefill ~150 token/s, tức TTFT ~20 s, chậm hơn A vài chục lần. README đã kể kết quả của GV nên chúng tôi đoán B·reuse 256 cũng không cứu được (cache_n gần 0 như B·reuse 0).

**Đo** (Qwen3-1.7B-Q8_0, `-np 1`, `-c 8192`, 20 lượt + 1 lượt warm-up không tính, `n_predict` 8):

| Biến thể | TTFT trung vị | TTFT min–max | prompt_n trung vị (token tính lại) | cache_n trung vị (token lấy từ cache) |
|---|---|---|---|---|
| A · reuse 0 | **2602 ms** | 2135–3229 ms | 42,5 | 2990 |
| B · reuse 0 | **87439 ms** | 84391–126856 ms | 3018,5 | 14 |
| B · reuse 256 | **101180 ms** | 84844–113252 ms | 3018,5 | 14 |

`cache_n` nói rõ chuyện gì xảy ra. Ở A, mỗi lượt lấy 2.990 token từ cache và chỉ tính lại 35–51 token (giờ + câu hỏi). Ở B, chỉ 13–16 token đầu (`<|im_start|>system\nThời điểm hiện tại: …` tới trước chữ số giờ) khớp cache, sau đó một chữ số giờ đổi là toàn bộ ~3.000 token phía sau phải tính lại. B chậm hơn A khoảng **34 lần**.

`--cache-reuse 256` không cứu được B: `cache_n` vẫn 14, `prompt_n` vẫn ~3.018 ở mọi lượt. Trong b12977, vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên token giờ mới chặn mọi khớp phía sau. B·reuse 256 có trung vị cao hơn B·reuse 0 (101 s so với 87 s), nhưng không phải do reuse: 3 lượt đầu của nó (87,5 / 84,8 / 85,0 s) bằng B·reuse 0, sau đó tăng dần lên 98–113 s. Máy đã chạy prefill liên tục gần 1 giờ (chip U 15 W trong laptop mỏng), nên chúng tôi cho là do CPU nóng và hạ xung (tốc độ prefill trung vị tụt từ 34,6 xuống 29,9 token/s với cùng số token).

Thí nghiệm tuỳ chọn `--trim-demo` cho thấy reuse dùng để làm gì: prompt mới **bỏ** đoạn ghi chú ca trước ở đầu. Với reuse 0, `cache_n` = 3, TTFT 84246 ms. Với reuse 256, `cache_n` = 3002, chỉ tính lại 1 token, TTFT **409 ms**, nhanh hơn khoảng 200 lần.

**So với dự đoán:** đúng chiều (B chậm hơn A vài chục lần) và đúng ở chỗ reuse 256 không cứu được B. Sai ở độ lớn: (1) prefill trên CPU này chỉ ~35 token/s chứ không phải 150, nên B mất ~87 s chứ không phải ~20 s; (2) A mất 2,6 s chứ không dưới 1 s, vì 42 token đuôi chỉ chạy được 16 token/s. Với batch nhỏ, CPU không tận dụng được kernel matmul như ở pp512, nên mỗi token đắt gần bằng một bước decode. Điểm (2) quan trọng cho task 4: ngay cả khi cache trúng hoàn toàn, TTFT của một request đã ~2,6 s, vượt SLO 2 s.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 16:59 ngày 08/12/2026; số đo đầu tiên của task 3 lúc 20:40): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với BF16. Lý do: Trợ lý Vận hành phải chép đúng mã đơn, biển số, giờ vào tool call, nên chúng tôi đặt ngưỡng chặt hơn ví dụ của GV cho 0.6B (0,10 / 85 %). Trên 30 câu, ngưỡng 5 điểm cho phép tụt 1 câu (3,3 điểm), tụt 2 câu (6,7 điểm) là trượt.

Base logits: tự tính từ Qwen3-1.7B-BF16 (unsloth, kiểm sha256) bằng `llama-perplexity --kl-divergence-base`, 8 chunk × 512 token văn bản `data/logix/kld_text.txt`. Q8_0 và Q4_K_M tự `llama-quantize` từ đúng file BF16 đó (không dùng imatrix). Tốc độ: `llama-bench` pp512 / tg128, lặp **5** lần, mean ± stddev.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL Q/base | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-BF16 | 3.21 | 4.7 ± 0.02 | 57.0 ± 0.8 | 0 (base) | 100.0 | 1.0008 | 20 | qua (tham chiếu) |
| Qwen3-1.7B-Q8_0 | 1.71 | 8.8 ± 0.3 | 40.3 ± 0.4 | 0.0024 | 96.72 | 1.0034 | 22 | qua |
| Qwen3-1.7B-Q4_K_M | 1.03 | 13.0 ± 0.3 | 88.7 ± 0.6 | 0.0363 | 86.57 | 1.0134 | 17 | **trượt** |

Q4_K_M qua ngưỡng KLD (0,036 ≤ 0,05) nhưng **trượt cửa 1** vì chỉ 86,57 % token đầu trùng với BF16 (cần ≥ 90 %), và **trượt cửa 3** vì tụt 3 câu (20 → 17, 10 điểm %). So với BF16, nó sai thêm 4 câu (vi06, vi08, vi21, vi28) và đúng thêm 1 câu (vi17). Q8_0 gần như không đổi phân phối (KLD 0,0024, 96,7 % trùng top-1) và được 22/30, hơn BF16 2 câu. 30 câu không đủ để nói Q8_0 "tốt hơn" BF16; chênh ±2 câu nằm trong nhiễu. Cửa 2 (context dài) chưa đo.

Decode (tg128) tăng đúng theo số byte trọng số phải đọc mỗi token: 4,7 → 8,8 → 13,0 t/s khi file nhỏ dần 3,21 → 1,71 → 1,03 GiB. Đây là pha bị giới hạn bởi băng thông RAM. **Prefill (pp512) trên máy này cũng đổi theo quant, nhưng không theo kích thước:** Q4_K_M 88,7, BF16 57,0, Q8_0 chỉ 40,3 t/s, với độ lệch chuẩn dưới 1 t/s nên không phải nhiễu. Điều này trái với câu "quant không tăng tốc prefill" của README, vốn đúng trên GPU M4. Trên CPU, prefill bị giới hạn bởi sức tính, nên tốc độ phụ thuộc kernel matmul mà mỗi kiểu trọng số được dùng. Log `llama-server -v` (`results/logs/repack-check-*.log`) cho thấy Q4_K_M được repack 645 MiB trọng số sang layout `CPU_REPACK` xen kẽ cho AVX2, còn ở Q8_0 và BF16 cả 311 tensor đều báo "cannot be used with preferred buffer type CPU_REPACK", nên chạy kernel thường. Điều đó giải thích vì sao Q4_K_M dẫn đầu prefill. Riêng chuyện BF16 nhanh hơn Q8_0 thì chúng tôi chưa giải thích chắc chắn được (có thể do đường matmul khác nhau cho hai kiểu này). Hệ quả cho serving: trên CPU này, bản qua gate (Q8_0) lại là bản prefill chậm nhất, nên TTFT của nó sẽ cao hơn Q4_K_M khoảng 2 lần.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và dự đoán, ghi lúc 17:01 ngày 08/12/2026, trước khi đo:** SLO TTFT p95 ≤ 2 s, ITL ≤ 100 ms (mặc định của đề, giữ nguyên). Máy chỉ có CPU (2 nhân P + 8 nhân E, không GPU rời), nên chúng tôi đoán decode bị giới hạn bởi băng thông RAM: `-np 2` gộp hai request vào một bước decode gần như miễn phí nên knee cao hơn `-np 1`; `-np 4` làm mỗi bước decode chậm rõ (ITL có thể vượt 100 ms) và phần prefill đuôi câu hỏi của 4 request chen nhau, nên knee không cao hơn `-np 2`.

**Cách đo:** Qwen3-1.7B-Q8_0 (bản qua gate). Tải open-loop Poisson, 20 request mỗi mức, cùng một chuỗi đến (seed 22) cho mọi mức và mọi `-np`. Prompt bố cục A (khối 3k token chung đã nằm trong cache mọi slot sau warm-up). `n_predict` 32 với `ignore_eos`, `-c = 4096 × -np`, request quá 30 s bị tính là lỗi.

Lần chạy đầu dùng rate tự chọn (0,5–3 × tốc độ một request chạy một mình: 0,069 … 0,416 req/s). Ở mọi `-np`, mức thấp nhất 0,069 req/s đã cho p95 9–16 s, vượt 2,5 × SLO, nên script dừng sau đúng một mức. Số đó giữ nguyên ở `results/sweep-run1-autorates.json`. Lần chạy thứ hai (`results/sweep.json`, hình dưới) dùng 4 mức cố định 0,04 / 0,069 / 0,1 / 0,14 req/s và tắt luật dừng sớm (`--stop-factor 100`) để thấy cả đường. SLO giữ nguyên như đã ghi.

Một request chạy một mình (server rảnh): TTFT 2,93 s, cả request 7,60 s (`-np 1`); 3,14 s / 8,66 s (`-np 4`); riêng `-np 2` đo được 6,46 s / 11,66 s, cao bất thường so với hai mức kia, nhiều khả năng do nhiễu của máy.

| rate (req/s) | p95 TTFT `-np 1` | `-np 2` | `-np 4` | ITL p50 `-np 1` / `2` / `4` | xong (req/s) `-np 1` / `2` / `4` |
|---|---|---|---|---|---|
| 0,040 | 12,84 s | 9,90 s | 5,48 s | 152 / 200 / 202 ms | 0,039 / 0,039 / 0,039 |
| 0,069 | 15,02 s | 11,86 s | 7,27 s | 155 / 195 / 299 ms | 0,066 / 0,067 / 0,067 |
| 0,100 | 22,47 s (2 lỗi timeout) | 13,15 s | 5,09 s | 185 / 320 / 203 ms | 0,083 / 0,094 / 0,097 |
| 0,140 | 25,35 s | 17,19 s | 5,76 s | 143 / 314 / 386 ms | 0,116 / 0,129 / 0,133 |

**Knee: không có, ở cả ba `-np`.** Không mức nào có p95 TTFT ≤ 2 s, và goodput bằng 0 ở mọi điểm: không một request nào đạt cả hai giới hạn SLO (`slo_ok_frac` = 0). Riêng ITL đã vượt 100 ms ngay cả khi chạy một mình (143–155 ms ở `-np 1`), vì decode Q8_0 ở context 3k token trên CPU này chỉ ~6,5–7 token/s (tg128 ở context rỗng là 8,8 t/s). Mức tải thấp hơn cũng không cứu được: SLO đã vỡ khi không có hàng chờ.

**Thêm slot:** p95 TTFT giảm rõ ở mọi mức (0,04 req/s: 12,8 → 9,9 → 5,5 s; 0,14 req/s: 25,4 → 17,2 → 5,8 s). Với 1 slot, một request mới phải chờ trọn 7–8 s của các request đến trước. Với 4 slot, nó được bắt đầu prefill ~40 token đuôi ngay, xen với decode của request khác. Cái giá là mỗi bước decode chậm hơn: ITL p50 từ ~150 ms lên 200–390 ms, ITL p95 lên tới 588 ms ở `-np 4`, 0,14 req/s. Ở 0,14 req/s, `-np 1` chỉ xong 0,116 req/s (p50 TTFT đã 17,4 s, hàng chờ đang dài ra), còn `-np 4` theo kịp (0,133). `-np 4` ở 0,1 req/s (5,09 s) thấp hơn ở 0,069 (7,27 s): răng cưa của 20 request, không phải xu hướng.

**So với dự đoán:** đúng là ITL tăng khi thêm slot. Sai ở hai chỗ: (1) không có knee nào, kể cả `-np 2`; (2) `-np 4` không thua `-np 2` mà cho p95 TTFT thấp nhất. Trên CPU này, request đầu tiên đã chiếm 7–8 s, nên chi phí xếp hàng ở 1–2 slot lớn hơn chi phí decode chậm đi khi chạy 4 slot.

*Tham khảo, chọn sau khi đã thấy số nên không thay SLO và không phải knee:* nếu Trợ lý Vận hành chấp nhận TTFT p95 ≤ 8 s và bỏ giới hạn ITL, chỉ `-np 4` giữ được tới mức cao nhất đã đo (0,14 req/s); `-np 1` và `-np 2` vỡ ngay từ 0,04 req/s.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-1.7B thay vì Qwen3-8B. Mạng ~2 MB/s (13,7 GB của 8B mất hơn 2 giờ tải) và máy chỉ có CPU: với 8B, mọi số tốc độ chậm thêm vài lần, nên kết luận "không đạt SLO" chỉ càng chắc hơn.
- **Quant tự làm:** Q8_0 và Q4_K_M được `llama-quantize` từ BF16, không dùng imatrix. Bản Q4_K_M dựng sẵn có imatrix có thể cho KLD và điểm tiếng Việt khác.
- **Nhiệt và nguồn:** chip U 15 W nóng dần sau gần 1 giờ prefill liên tục (prefill trung vị ở task 2 tụt từ 34,6 xuống 29,9 token/s). Phần đầu của sweep lần hai (`-np 1`) chạy một phần bằng pin. Đối chiếu ở cùng mức 0,069 req/s, cùng seed với lần một (cắm sạc): p95 15,02 s so với 16,16 s, ITL p50 155 so với 169 ms, nên chênh trong mức nhiễu nhưng không bằng 0. Nhiễu giữa các lần đo trên máy này lớn: request một mình của `-np 2` mất 6,46 s so với ~3 s ở `-np 1` và `-np 4`. Chỉ so số trong cùng một lượt đo.
- **Không tinh chỉnh engine:** dùng mặc định 10 luồng (gồm cả 8 nhân E), không thử `-t`, KV q8_0 hay Vulkan trên GPU tích hợp. Một trong các thay đổi đó có thể đổi số, nhưng khó bù được khoảng cách tới ITL 100 ms.
- **Mẫu nhỏ:** 20 request mỗi mức rate (p95 là giá trị thứ 19), chỉ 4 mức rate. Tập văn bản KLD nhỏ (8 chunk × 512 token văn bản LogiX tự sinh). 30 task tiếng Việt chỉ đủ thấy chênh lớn; chênh ±2 câu là nhiễu.
- **Gate:** ngưỡng do chúng tôi chọn. Với ngưỡng ví dụ của GV (0,10 / 85 %), Q4_K_M sẽ qua cửa 1 nhưng vẫn trượt cửa 3 (tụt 10 điểm > 5), nên khuyến nghị không đổi. Cửa 2 (context dài) chưa đo.
- **Chỉnh starter cho Windows (không đổi cách đo):** `servekit/server.py` dừng server bằng `terminate()` thay vì SIGINT (Windows không gửi được SIGINT qua `Popen`) và tìm được `llama-server.exe`; `steps/_common.py` ghi được tên chip/RAM trên Windows. Mọi script chạy với `PYTHONUTF8=1` vì console Windows mặc định cp932 không in được tiếng Việt.
