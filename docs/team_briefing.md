# Smart Buildings — tài liệu trình bày cho nhóm

## Bàn giao code truyền thống cho nhóm tối ưu/RL

**Trạng thái: phần điều khiển truyền thống đã hoàn thành và có kết quả đánh giá. Phần huấn luyện RL chưa được triển khai.**

| Thành phần bàn giao | Vị trí | Dùng để làm gì |
| --- | --- | --- |
| Policy theo luật của nhóm: `simple_rule_zone_ahu` | [`simple_rule.py`](../smart_buildings/baselines/simple_rule.py), `ZoneDemandAhuPolicy` | Điểm bắt đầu để đọc và sửa luật HVAC. Bật AHU theo zone lệch nhiệt nhiều nhất; điều khiển cửa gió và van theo từng zone; áp suất vẫn dựa trên sai lệch trung bình. Không cần huấn luyện. |
| Đối chứng truyền thống mạnh: `pid_water` | [`pid_plus.py`](../smart_buildings/baselines/pid_plus.py), `PIDWaterResetPolicy` | Mốc chính để đánh giá RL so với điều khiển truyền thống. Đừng chỉ so RL với `simple_rule_zone_ahu`. |
| Đối chứng bổ sung: `fixed_setpoint` | [`fixed_setpoint.py`](../smart_buildings/baselines/fixed_setpoint.py), `FixedSetpointPolicy` | So với chiến lược giữ cùng dải tiện nghi cả ngày. |
| Bộ đánh giá và chấm điểm | [`evaluate.py`](../smart_buildings/evaluate.py), `POLICY_MAP` và `run_policy`; [`score_leaderboard.py`](../score_leaderboard.py) | Chạy đối chứng và policy mới trên đúng cùng kịch bản, số bước và hàm thưởng. |
| Policy ML riêng: `transfer` | [`transfer_policy.py`](../smart_buildings/baselines/transfer_policy.py), `TransferPolicy` | Mốc so với bộ điều khiển có mô hình dự báo nhiệt. Đây không phải code truyền thống và cũng không phải RL. |

**Lệnh chạy đối chứng** (từ thư mục gốc repo, trong môi trường Python đã cài dependencies):

```bash
python -m smart_buildings.evaluate --policies simple_rule_zone_ahu pid_water fixed_setpoint --buildings building_train_7 --weathers atlanta_8 fairbanks_7 phoenix_3 --steps 8640 --results-dir results/rl_baseline_check
```

Khi bàn giao chỉ phần theo luật, giữ `transfer_policy.py` của nhánh đích; không đưa bản ML cục bộ của file này lên nếu không kèm module ML mà nó import.

Một lượt chạy ngắn có thể kiểm tra kết nối policy với môi trường, nhưng **không so điểm với lượt đầy đủ 8.640 bước**. Xem bảng kết quả ở mục 5. Các file `summary.json` gốc được giữ cục bộ trong `results/zone_ahu_validation/`.

**Phần nhóm RL cần làm:** xây quy trình huấn luyện và tách ca dùng để huấn luyện/chỉnh tham số khỏi ca dùng để đánh giá cuối. Khi đánh giá, bọc policy RL để nhận `obs` qua `get_action(obs)` và trả `discrete_action` (`0/1`) cùng `continuous_action` (`[-1, 1]`), đúng kích thước từ `action_spec`. Đọc metadata để ánh xạ thiết bị; không gán cứng số zone hoặc AHU. Đăng ký RL dưới khóa riêng trong `POLICY_MAP`; giữ nguyên các đối chứng và `transfer`. So sánh điểm tổng lẫn ba khoản phạt trên cùng kịch bản.

**Mở đầu trong 30 giây:** Mỗi 5 phút, bộ điều khiển nhìn trạng thái tòa nhà và chọn lệnh HVAC. Lệnh đó thay đổi nhiệt độ và năng lượng tiêu thụ trong mô phỏng. Ta muốn phòng đủ dễ chịu khi có người mà không lãng phí năng lượng hay phát thải. Bài khó ở chỗ một AHU cấp gió cho nhiều phòng, và cùng một policy phải vận hành được trên tòa nhà có cấu trúc khác.

## 1. Bài toán thực sự là gì?

- **Đầu vào (`obs`):** nhiệt độ và dải nhiệt mục tiêu của các zone, trạng thái thiết bị, nhiệt độ ngoài trời, thời gian và tín hiệu sử dụng tòa nhà. `building_meta_data` cho biết cảm biến nào thuộc phòng nào, phòng nào thuộc AHU nào, và vị trí lệnh trong mảng. Không gán cứng chỉ số theo một tòa.
- **Đầu ra (`get_action`):** lệnh bật/tắt từng AHU (máy xử lý không khí) và bơm nước nóng; lệnh liên tục cho nhiệt độ gió/nước cấp, áp suất, tỷ lệ gió hồi, cửa gió và van sưởi lại từng zone. `0` trong mảng liên tục là giữa dải, không phải tắt.
- **Vòng lặp:** `obs → get_action(obs) → env.step(action) → obs mới + reward`. Policy chọn lệnh, simulator tính hậu quả. Đây là điều khiển tuần tự, không phải dự đoán một nhãn cố định.
- **Điểm:** reward là âm của tổng ba khoản phạt đã chuẩn hóa: tiện nghi × 0,6, chi phí năng lượng × 0,2, carbon × 0,2. Không có người thì thành phần tiện nghi bằng 0, nhưng dùng năng lượng vẫn bị tính. Điểm một kịch bản là độ lớn reward trung bình mỗi bước, thấp hơn tốt hơn. Một lượt đầy đủ là 30 ngày = 8.640 bước; chạy 288 bước chỉ để kiểm tra tích hợp.
- **Tổng quát hóa:** starter kit có 30 kịch bản công khai. Test chính thức Kaggle dùng tòa nhà và dải thời tiết khác. Kết quả chạy cục bộ, kể cả validation theo tòa, không phải điểm Kaggle.

Mở code theo thứ tự: [`evaluate.py`](../smart_buildings/evaluate.py) (`POLICY_MAP`, `run_policy`) → policy tương ứng → [`environment.py`](../smart_buildings/smart_control/environment/environment.py) (`step`) → [`setpoint_energy_carbon_regret.py`](../smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py) (`compute_reward`). [`score_leaderboard.py`](../score_leaderboard.py) tổng hợp điểm qua các kịch bản.

## 2. Hai nhánh đang có trong repo

**Nhánh theo luật — để hiểu hệ thống và có đối chứng.** Mỗi lần chỉ đổi một quyết định, rồi chạy cùng kịch bản và xem riêng ba khoản phạt. Các biến thể nằm chung trong [`simple_rule.py`](../smart_buildings/baselines/simple_rule.py), không tự học từ dữ liệu:

| Policy | Class | Thay đổi so với bước trước |
| --- | --- | --- |
| `simple_rule` | `SimpleRulePolicy` | Bật AHU khi trung bình các zone lệch dải comfort/eco; quạt tối đa khi bật, bơm nước nóng chỉ bật khi cần sưởi. |
| `simple_rule_prop_fan` | `ProportionalFanPolicy` | Áp suất tăng theo sai lệch trung bình, đạt tối đa tại 2°C; bản 1°C (`FastRampFanPolicy`) là phép thử độ nhạy và thua bản 2°C trên ba ca phát triển. |
| `simple_rule_zone_vav` | `ZoneVavPolicy` | Giữ quyết định AHU và áp suất; mở cửa gió và van sưởi theo nhu cầu từng zone, thay vì áp một lệnh cho cả nhóm. |
| `simple_rule_zone_ahu` | `ZoneDemandAhuPolicy` | Bật nếu một zone ngoài dải; chọn sưởi/làm mát theo phía lệch nhiều nhất, hòa thì làm mát. Áp suất vẫn theo sai lệch trung bình. |

Ví dụ để nói khi trình bày: dải 21–24°C, hai phòng 19°C và 27°C có trung bình 23°C. Bản `zone_vav` vẫn tắt AHU; bản `zone_ahu` bật làm mát vì lệch nóng 3°C lớn hơn lệch lạnh 2°C. Vì trung bình trong dải, nó yêu cầu áp suất tối thiểu. Điều này không có nghĩa là cả hai phòng được xử lý cùng lúc.

**Nhánh ML — policy nộp bài `transfer`.** Thu thập chuyển tiếp từ simulator, rồi học có giám sát dự đoán **độ thay đổi nhiệt độ của một zone sau 5 phút** từ trạng thái và hành động. Mỗi zone dùng cùng bộ đặc trưng, nên tòa khác số phòng vẫn dùng được cùng mô hình. Khi vận hành, bộ điều khiển dùng dự báo để ước lượng lúc cần làm mát/sưởi trước giờ sử dụng và so các phương án AHU theo mục tiêu xấp xỉ tiện nghi–năng lượng–carbon. Đây là bộ điều khiển có mô hình nhiệt học từ dữ liệu; mô hình **không** xuất thẳng toàn bộ lệnh và **không** phải RL thuần.

| Bước | Vị trí trong repo |
| --- | --- |
| Thu thập dữ liệu | `scripts/collect_thermal_data.py` |
| Trích đặc trưng theo zone | `smart_buildings/ml/thermal_features.py` |
| Huấn luyện và đánh giá dự báo | `scripts/train_thermal_model.py`; mô hình chọn là `HistGradientBoostingRegressor` |
| Chọn lệnh trong lúc mô phỏng | `smart_buildings/ml/mpc_controller.py`, `MLModelPredictivePolicy.get_action` |
| Điểm vào policy nộp bài | [`transfer_policy.py`](../smart_buildings/baselines/transfer_policy.py), `TransferPolicy` |

## 3. Baseline có sẵn hoạt động thế nào?

Baseline là đối chứng, không phải thành phần được cộng vào điểm. Dùng cùng kịch bản và cùng số bước để phân biệt thay đổi có ích với điểm đẹp do chọn ca dễ.

| Baseline | Luật quyết định | File và class |
| --- | --- | --- |
| `bang_bang` | Lấy trung bình theo AHU; ngoài dải thì bật và yêu cầu mức quạt tối đa, trong dải thì tắt. Các VAV thuộc AHU nhận cùng chế độ. | [`bang_bang.py`](../smart_buildings/baselines/bang_bang.py), `BangBangPolicy` |
| `pid` | Tính sai lệch của trung bình so với dải; trong dải thì nghỉ. Ngoài dải, tính tín hiệu điều khiển từ sai lệch hiện tại, tích lũy và biến thiên theo các hệ số cấu hình. Áp suất tăng theo độ lớn tín hiệu; VAV có lệnh theo từng zone. | [`pid.py`](../smart_buildings/baselines/pid.py), `PIDPolicy` |
| `fixed_setpoint` | Chạy cùng logic `pid`, nhưng dùng dải comfort cả ngày thay vì nới dải ngoài giờ. Tên gọi là cố định **dải mục tiêu**, không phải giữ quạt hay nhiệt độ gió cấp ở một mức. | [`fixed_setpoint.py`](../smart_buildings/baselines/fixed_setpoint.py), `FixedSetpointPolicy` |
| `pid_water` | Controller mở rộng theo họ PID: điều tiết van sưởi lại theo nhu cầu từng zone và đặt nhiệt độ nước nóng theo nhu cầu toàn tòa, có xét mức gắng sức của phía cấp gió. Không phải chỉ bật/tắt bơm. | [`pid_plus.py`](../smart_buildings/baselines/pid_plus.py), `PIDWaterResetPolicy`, `_water_fraction` |

`all_off` là đối chứng phụ để thấy chuyện gì xảy ra khi luôn tắt thiết bị; không thuộc bốn baseline tham chiếu. `transfer` là lời giải ML của dự án, không phải baseline có sẵn của cuộc thi.

## 4. Đã hoàn thành gì?

| Thí nghiệm đã hoàn thành | Kết quả cục bộ |
| --- | --- |
| `simple_rule` vs `bang_bang` trên Fairbanks, tòa 1 | Cùng điểm 0,28693; CSV reward và các log được đối chiếu giống nhau. Chỉ kết luận cho ca đó. |
| Áp suất 2°C vs tối đa ngay | Trung bình 0,28612 → 0,24106 (**giảm 15,75%**). |
| VAV theo từng zone vs áp suất 2°C | 0,24106 → 0,21524 (**giảm 10,71%**); cả ba khoản phạt giảm trên cả ba ca. |
| Bật AHU theo zone lệch nhất vs VAV theo zone | 0,21524 → 0,20701 (**giảm 3,83%**); đây là bản tốt nhất trong họ `simple_rule` trên ba ca phát triển. |
| `transfer` trên 30 kịch bản công khai (kết quả đã lưu) | 0,02680 so với `pid_water` 0,05414. Trên 10 ca của hai tòa không dùng huấn luyện mô hình nhiệt: 0,03012 so với 0,05555. Không phải điểm test ẩn. |

Ba cải tiến theo luật dùng cùng bộ Fairbanks/Phoenix tòa 1 và Singapore tòa 8; không lấy mức giảm trên đó làm bằng chứng tổng quát hóa. Mô hình nhiệt được huấn luyện trên tòa 1, 2, 4, 5 và đánh giá trên tòa 7, 8. Báo cáo và dữ liệu đầy đủ được giữ cục bộ.

## 5. Đang làm gì tiếp theo?

Đã chạy đủ **12 lượt × 8.640 bước** trên tòa 7, trên ba kịch bản chưa dùng để phát triển `simple_rule`. Điểm thấp hơn tốt hơn:

| Kịch bản | `zone_ahu` | `fixed_setpoint` | `pid_water` | `transfer` |
| --- | ---: | ---: | ---: | ---: |
| `atlanta_8` | 0,17674 | 0,05921 | 0,04722 | **0,02385** |
| `fairbanks_7` | 0,16468 | 0,08209 | 0,05337 | **0,03028** |
| `phoenix_3` | 0,22209 | 0,15547 | 0,04316 | **0,02454** |
| Trung bình đều | 0,18784 | 0,09892 | 0,04792 | **0,02622** |

**Kết luận:** `transfer` đứng đầu cả ba ca; `zone_ahu` là bản theo luật của nhóm nhưng vẫn thua các đối chứng mạnh. Đây không phải test ẩn Kaggle.

**Tiếp theo:** so RL với `pid_water` trên cùng kịch bản; nếu muốn đo riêng lợi ích của dự báo trong `transfer`, chỉ thay quyết định dùng dự báo và giữ nguyên phần điều khiển còn lại.

## 6. Chia phần trình bày cho ba người

1. Môi trường và metric: giải thích `obs → action → reward`, AHU/VAV và sự đánh đổi giữa tiện nghi, chi phí, carbon.
2. Baseline và đối chứng: mở `simple_rule.py`, trình bày ví dụ hai phòng và giải thích vì sao dùng `pid_water` làm mốc mạnh.
3. ML và kết quả: giải thích mô hình học `ΔT`, cách chia tập theo tòa và giới hạn của kết quả cục bộ.
