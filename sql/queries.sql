-- Bước 3: toàn bộ truy vấn SQL (DuckDB) đã chạy trong Buoc3_SQL_dac_trung.ipynb, theo đúng thứ tự.
-- Q0-Q5: kiểm tra và ghép; Q1: RQ1a; Q4: RQ1b; Q3: đặc trưng và chia tập; Q8-Q9: kiểm tra và lưu.

-- [Q0] Nạp file ③ vào bảng raw (ép ts về TIMESTAMP thường)
CREATE OR REPLACE TABLE raw AS
SELECT * REPLACE (CAST(ts AS TIMESTAMP) AS ts)
FROM read_parquet('data/processed/scan_clean.parquet');

-- [Q5a] Đếm cặp (trạm, giờ) bị trùng
SELECT COUNT(*) AS n_duplicate_keys
FROM (SELECT station, ts, COUNT(*) AS n FROM raw GROUP BY station, ts HAVING COUNT(*) > 1);

-- [Q5b] Số giờ mỗi trạm so với số giờ đáng lẽ phải có
SELECT station, COUNT(*) AS n_hours, MIN(ts) AS first_ts, MAX(ts) AS last_ts,
       date_diff('hour', MIN(ts), MAX(ts)) + 1 AS expected_hours
FROM raw GROUP BY station ORDER BY station;

-- [Q5c] Đếm chỗ hai giờ liên tiếp không cách nhau đúng 1 giờ
SELECT COUNT(*) AS n_gaps
FROM (SELECT date_diff('minute', LAG(ts) OVER (PARTITION BY station ORDER BY ts), ts) AS step_min FROM raw)
WHERE step_min IS NOT NULL AND step_min <> 60;

-- [Q5d] Số giá trị, nhỏ nhất, lớn nhất của từng biến
SELECT variable, COUNT(*) AS n_values, MIN(value) AS min_value, MAX(value) AS max_value
FROM (UNPIVOT raw ON sm2, sm4, sm8, sm20, sm40, st2, st8, prcp_mm, tair, rh, srad, wind_ms
      INTO NAME variable VALUE value)
GROUP BY variable ORDER BY variable;

-- [Q2a] Bảng trạm: thông tin Bước 2 + toạ độ AWDB; điền độ cao còn thiếu
CREATE OR REPLACE TABLE stations AS
SELECT s.station, s.name, s.state, s.network, s.region,
       COALESCE(CAST(s.elevation_m AS DOUBLE), ROUND(c.elevation_ft_awdb * 0.3048)) AS elevation_m,
       c.lat, c.lon,
       CAST(s.selected AS BOOLEAN) AS selected
FROM read_csv_auto('data/processed/stations_selected.csv') AS s
LEFT JOIN read_csv_auto('data/interim/station_coords_awdb.csv') AS c USING (station);

-- [Q2b] Mã trạm trong bảng trạm không được trùng
SELECT COUNT(*) AS n_rows, COUNT(DISTINCT station) AS n_stations FROM stations;

-- [Q2c] LEFT JOIN số liệu giờ với bảng trạm
CREATE OR REPLACE TABLE joined AS
SELECT r.*, s.name, s.state, s.region, s.elevation_m, s.selected
FROM raw AS r LEFT JOIN stations AS s USING (station);

-- [Q2d] Số dòng trước/sau và tỷ lệ khớp
SELECT (SELECT COUNT(*) FROM raw) AS rows_before, COUNT(*) AS rows_after,
       COUNT(region) AS rows_matched,
       COUNT(DISTINCT station) AS stations, COUNT(DISTINCT station) FILTER (WHERE region IS NOT NULL) AS stations_matched
FROM joined;

-- [Q2e] Giữ 22 trạm đã chọn: bảng hourly dùng cho mọi mục sau
CREATE OR REPLACE TABLE hourly AS
SELECT * EXCLUDE (selected) FROM joined WHERE selected ORDER BY station, ts;

-- [Q2e_drop] Xoá bảng trung gian cho nhẹ bộ nhớ
DROP TABLE joined;

-- [Q2f] Số trạm và số dòng theo vùng sau khi lọc
SELECT region, COUNT(DISTINCT station) AS n_stations, COUNT(*) AS n_rows FROM hourly GROUP BY region ORDER BY region;

-- [Q2g] Bảng mô tả 22 trạm cho bài
SELECT station, name, state, region, elevation_m, lat, lon FROM stations WHERE selected ORDER BY region, state, station;

-- [Q1a] Chuyển 5 tầng độ ẩm sang dạng dài (2019-2024)
CREATE OR REPLACE TABLE sm_long AS
SELECT station, region, ts, depth, sm
FROM (UNPIVOT (SELECT station, region, ts, sm2, sm4, sm8, sm20, sm40 FROM hourly WHERE year(ts) BETWEEN 2019 AND 2024)
      ON sm2, sm4, sm8, sm20, sm40 INTO NAME depth VALUE sm);

-- [Q1b] Trung bình trạm × tầng × tháng, chỉ giữ ô đủ giờ (HAVING)
CREATE OR REPLACE TABLE q1_cell AS
SELECT station, region, depth, month(ts) AS month, AVG(sm) AS sm_mean, COUNT(*) AS n_hours
FROM sm_long
GROUP BY station, region, depth, month(ts)
HAVING COUNT(*) >= 500;

-- [Q1c] Độ lệch theo tháng so với mức bình thường của chính trạm, gộp mỗi trạm một phiếu
WITH base AS (               -- mức bình thường: trung bình các tháng hợp lệ của trạm
    SELECT station, depth, AVG(sm_mean) AS base
    FROM q1_cell GROUP BY station, depth
    HAVING COUNT(*) >= 10
), anom AS (
    SELECT c.station, c.region, c.depth, c.month, c.n_hours, c.sm_mean - b.base AS anom
    FROM q1_cell AS c JOIN base AS b USING (station, depth)
)
SELECT 'all' AS grp, depth, month, AVG(anom) AS anom_mean, COUNT(*) AS n_stations, SUM(n_hours) AS n_hours
FROM anom GROUP BY depth, month
UNION ALL
SELECT region AS grp, depth, month, AVG(anom), COUNT(*), SUM(n_hours)
FROM anom GROUP BY region, depth, month
ORDER BY grp, depth, month;

-- [Q1d] Theo từng trạm: biên độ trong năm và tháng đỉnh của mỗi tầng (dùng ở 3.5)
SELECT station, region, depth,
       MAX(sm_mean) - MIN(sm_mean) AS amplitude,
       arg_max(month, sm_mean) AS peak_month,
       COUNT(*) AS n_months
FROM q1_cell GROUP BY station, region, depth
HAVING COUNT(*) >= 10
ORDER BY station, depth;

-- [Q1e] Bảng phụ: độ lệch theo năm (giải thích cách chia train/test)
WITH cell AS (
    SELECT station, depth, year(ts) AS year, AVG(sm) AS sm_mean
    FROM sm_long GROUP BY station, depth, year(ts)
    HAVING COUNT(*) >= 4380
), base AS (SELECT station, depth, AVG(sm_mean) AS base FROM cell GROUP BY station, depth)
SELECT depth, year, AVG(sm_mean - base) AS anom_mean, COUNT(*) AS n_stations
FROM cell JOIN base USING (station, depth)
GROUP BY depth, year ORDER BY depth, year;

-- [Q1f] Thay đổi tuyệt đối giữa hai ngày liền nhau (trung bình ngày, ngày đủ giờ)
CREATE OR REPLACE TABLE q1_daily AS
WITH d AS (
    SELECT station, region, depth, CAST(ts AS DATE) AS day, AVG(sm) AS sm_day
    FROM sm_long GROUP BY station, region, depth, CAST(ts AS DATE)
    HAVING COUNT(*) >= 18
), c AS (
    SELECT *, sm_day - LAG(sm_day) OVER w AS d1, day - LAG(day) OVER w AS gap_days
    FROM d WINDOW w AS (PARTITION BY station, depth ORDER BY day)
)
SELECT station, region, depth, day, ABS(d1) AS abs_change FROM c WHERE gap_days = 1;

-- [Q1g] Tóm tắt thay đổi mỗi ngày theo tầng
WITH st AS (SELECT station, depth, AVG(abs_change) AS m FROM q1_daily GROUP BY station, depth)
SELECT d.depth, a.change_mean, d.change_median, d.change_p95, d.share_below_05, d.n_days, a.n_stations
FROM (SELECT depth, median(abs_change) AS change_median, quantile_cont(abs_change, 0.95) AS change_p95,
             AVG(CASE WHEN abs_change < 0.5 THEN 1.0 ELSE 0.0 END) AS share_below_05, COUNT(*) AS n_days
      FROM q1_daily GROUP BY depth) AS d
JOIN (SELECT depth, AVG(m) AS change_mean, COUNT(*) AS n_stations FROM st GROUP BY depth) AS a USING (depth);

-- [Q1h] Thay đổi trung bình mỗi ngày theo trạm × tầng (định nghĩa theo trạm)
SELECT station, depth, AVG(abs_change) AS change_mean FROM q1_daily GROUP BY station, depth;

-- [Q4a] Mưa 24 h tới, 72 h trước và giờ 24-95 sau mỗi giờ (kèm số giờ có số liệu)
CREATE OR REPLACE TABLE rain_flags AS
SELECT station, region, ts, prcp_mm,
       SUM(prcp_mm)   OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN CURRENT ROW AND 23 FOLLOWING) AS rain_next24,
       COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN CURRENT ROW AND 23 FOLLOWING) AS n_next24,
       SUM(prcp_mm)   OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 72 PRECEDING AND 1 PRECEDING) AS rain_prev72,
       COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 72 PRECEDING AND 1 PRECEDING) AS n_prev72,
       SUM(prcp_mm)   OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 24 FOLLOWING AND 95 FOLLOWING) AS rain_after,
       COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 24 FOLLOWING AND 95 FOLLOWING) AS n_after
FROM hourly WHERE year(ts) BETWEEN 2019 AND 2024;

-- [Q4b_main] Giờ bắt đầu mưa thoả điều kiện trận (ngưỡng 10 mm)
SELECT station, region, ts AS t0, rain_next24 AS rain24, rain_after
    FROM rain_flags
    WHERE prcp_mm > 0
      AND rain_next24 >= 10.0 AND n_next24 >= 22
      AND rain_prev72 < 1.0 AND n_prev72 >= 65
      AND n_after >= 65
    ORDER BY station, ts;

-- [Q4c_main] Nạp danh sách trận mưa
CREATE OR REPLACE TABLE ev_main AS
    SELECT * REPLACE (CAST(t0 AS TIMESTAMP) AS t0) FROM read_csv_auto('data/interim/rain_events_main.csv');

-- [Q4d_main] CTE nhiều bước: cửa sổ 96 h -> dạng dài -> mức trước mưa -> đỉnh -> mức tăng
CREATE OR REPLACE TABLE resp_main AS
    WITH win AS (            -- (1) từ 1 giờ trước mưa đến 95 giờ sau, cho từng trận
        SELECT e.event_id, date_diff('hour', e.t0, h.ts) AS k, h.sm2, h.sm4, h.sm8, h.sm20, h.sm40
        FROM ev_main AS e JOIN hourly AS h
          ON h.station = e.station AND h.ts BETWEEN e.t0 - INTERVAL 1 HOUR AND e.t0 + INTERVAL 95 HOUR
    ), win_long AS (         -- (2) 5 tầng thành dạng dài
        UNPIVOT win ON sm2, sm4, sm8, sm20, sm40 INTO NAME depth VALUE sm
    ), base AS (             -- (3) độ ẩm ngay trước mưa
        SELECT event_id, depth, sm AS base FROM win_long WHERE k = -1
    ), peak AS (             -- (4) đỉnh, giờ tới đỉnh, số giờ có số liệu trong cửa sổ
        SELECT event_id, depth, MAX(sm) AS peak, arg_max(k, sm) AS t_peak, COUNT(*) AS n_valid
        FROM win_long WHERE k BETWEEN 0 AND 95 GROUP BY event_id, depth
    )
    SELECT e.event_id, e.station, e.region, e.t0, e.rain24, e.rain_after, e.clean, p.depth,
           b.base, p.peak, p.peak - b.base AS rise, p.t_peak, p.n_valid,
           (p.peak - b.base) >= 1.0 AS responded
    FROM peak AS p JOIN base AS b USING (event_id, depth) JOIN ev_main AS e USING (event_id)
    WHERE p.n_valid >= 77;

-- [Q4f] Danh sách trận × tầng (đưa vào báo cáo)
SELECT * FROM resp_main ORDER BY event_id, depth;

-- [Q4e_resp_main_depth] Tổng hợp phản ứng theo depth (clean)
SELECT depth, COUNT(*) AS n_event_depth, COUNT(DISTINCT station) AS n_stations,
           median(rise) AS rise_median,
           AVG(CAST(responded AS DOUBLE)) AS share_responded,
           median(t_peak) FILTER (WHERE responded) AS t_peak_median_h,
           COUNT(*) FILTER (WHERE responded) AS n_responded
    FROM resp_main WHERE clean GROUP BY depth;

-- [Q4e_resp_main_depth] Tổng hợp phản ứng theo depth (TRUE)
SELECT depth, COUNT(*) AS n_event_depth, COUNT(DISTINCT station) AS n_stations,
           median(rise) AS rise_median,
           AVG(CAST(responded AS DOUBLE)) AS share_responded,
           median(t_peak) FILTER (WHERE responded) AS t_peak_median_h,
           COUNT(*) FILTER (WHERE responded) AS n_responded
    FROM resp_main WHERE TRUE GROUP BY depth;

-- [Q4e_resp_main_region] Tổng hợp phản ứng theo region, depth (clean)
SELECT region, depth, COUNT(*) AS n_event_depth, COUNT(DISTINCT station) AS n_stations,
           median(rise) AS rise_median,
           AVG(CAST(responded AS DOUBLE)) AS share_responded,
           median(t_peak) FILTER (WHERE responded) AS t_peak_median_h,
           COUNT(*) FILTER (WHERE responded) AS n_responded
    FROM resp_main WHERE clean GROUP BY region, depth;

-- [Q4g] Gán nhóm cỡ mưa cho từng trận
CREATE OR REPLACE TABLE resp_main_cls AS
SELECT *, CASE WHEN rain24 < 20 THEN '10-20 mm' WHEN rain24 < 40 THEN '20-40 mm' ELSE '>=40 mm' END AS rain_class
FROM resp_main;

-- [Q4e_resp_main_cls_rain_class] Tổng hợp phản ứng theo rain_class, depth (clean)
SELECT rain_class, depth, COUNT(*) AS n_event_depth, COUNT(DISTINCT station) AS n_stations,
           median(rise) AS rise_median,
           AVG(CAST(responded AS DOUBLE)) AS share_responded,
           median(t_peak) FILTER (WHERE responded) AS t_peak_median_h,
           COUNT(*) FILTER (WHERE responded) AS n_responded
    FROM resp_main_cls WHERE clean GROUP BY rain_class, depth;

-- [Q4b_s20] Giờ bắt đầu mưa thoả điều kiện trận (ngưỡng 20 mm)
SELECT station, region, ts AS t0, rain_next24 AS rain24, rain_after
    FROM rain_flags
    WHERE prcp_mm > 0
      AND rain_next24 >= 20.0 AND n_next24 >= 22
      AND rain_prev72 < 1.0 AND n_prev72 >= 65
      AND n_after >= 65
    ORDER BY station, ts;

-- [Q4c_s20] Nạp danh sách trận mưa
CREATE OR REPLACE TABLE ev_s20 AS
    SELECT * REPLACE (CAST(t0 AS TIMESTAMP) AS t0) FROM read_csv_auto('data/interim/rain_events_s20.csv');

-- [Q4d_s20] CTE nhiều bước: cửa sổ 96 h -> dạng dài -> mức trước mưa -> đỉnh -> mức tăng
CREATE OR REPLACE TABLE resp_s20 AS
    WITH win AS (            -- (1) từ 1 giờ trước mưa đến 95 giờ sau, cho từng trận
        SELECT e.event_id, date_diff('hour', e.t0, h.ts) AS k, h.sm2, h.sm4, h.sm8, h.sm20, h.sm40
        FROM ev_s20 AS e JOIN hourly AS h
          ON h.station = e.station AND h.ts BETWEEN e.t0 - INTERVAL 1 HOUR AND e.t0 + INTERVAL 95 HOUR
    ), win_long AS (         -- (2) 5 tầng thành dạng dài
        UNPIVOT win ON sm2, sm4, sm8, sm20, sm40 INTO NAME depth VALUE sm
    ), base AS (             -- (3) độ ẩm ngay trước mưa
        SELECT event_id, depth, sm AS base FROM win_long WHERE k = -1
    ), peak AS (             -- (4) đỉnh, giờ tới đỉnh, số giờ có số liệu trong cửa sổ
        SELECT event_id, depth, MAX(sm) AS peak, arg_max(k, sm) AS t_peak, COUNT(*) AS n_valid
        FROM win_long WHERE k BETWEEN 0 AND 95 GROUP BY event_id, depth
    )
    SELECT e.event_id, e.station, e.region, e.t0, e.rain24, e.rain_after, e.clean, p.depth,
           b.base, p.peak, p.peak - b.base AS rise, p.t_peak, p.n_valid,
           (p.peak - b.base) >= 1.0 AS responded
    FROM peak AS p JOIN base AS b USING (event_id, depth) JOIN ev_s20 AS e USING (event_id)
    WHERE p.n_valid >= 77;

-- [Q4e_resp_s20_depth] Tổng hợp phản ứng theo depth (clean)
SELECT depth, COUNT(*) AS n_event_depth, COUNT(DISTINCT station) AS n_stations,
           median(rise) AS rise_median,
           AVG(CAST(responded AS DOUBLE)) AS share_responded,
           median(t_peak) FILTER (WHERE responded) AS t_peak_median_h,
           COUNT(*) FILTER (WHERE responded) AS n_responded
    FROM resp_s20 WHERE clean GROUP BY depth;

-- [Q4h] Mức tăng trung bình theo từng giờ sau mưa (trận sạch)
WITH win AS (
    SELECT e.event_id, date_diff('hour', e.t0, h.ts) AS k, h.sm2, h.sm4, h.sm8, h.sm20, h.sm40
    FROM ev_main AS e JOIN hourly AS h
      ON h.station = e.station AND h.ts BETWEEN e.t0 - INTERVAL 1 HOUR AND e.t0 + INTERVAL 95 HOUR
    WHERE e.clean
), win_long AS (UNPIVOT win ON sm2, sm4, sm8, sm20, sm40 INTO NAME depth VALUE sm),
base AS (SELECT event_id, depth, sm AS base FROM win_long WHERE k = -1)
SELECT l.depth, l.k, AVG(l.sm - b.base) AS rise_mean, COUNT(*) AS n
FROM win_long AS l JOIN base AS b USING (event_id, depth)
WHERE l.k >= 0 GROUP BY l.depth, l.k ORDER BY l.depth, l.k;

-- [Q5e] Thay đổi trung bình mỗi ngày theo trạm × tầng
SELECT station, depth, AVG(abs_change) AS change_mean FROM q1_daily GROUP BY station, depth;

-- [Q5f] Mức ẩm sm8 trung bình theo trạm (2019-2024)
SELECT station, AVG(sm) AS sm8_mean FROM sm_long WHERE depth = 'sm8' GROUP BY station;

-- [Q5g] Giá trị tháng của từng trạm × tầng (để tính độ trễ pha)
SELECT station, depth, month, sm_mean FROM q1_cell;

-- [Q3a] Đặc trưng (chỉ quá khứ), mục tiêu (LEAD), cột thí nghiệm; giữ dòng 06:00
CREATE OR REPLACE TABLE feat_raw AS
WITH srad_night AS (       -- bức xạ ban đêm (00-04 h) theo trạm × ngày: phải gần 0
    SELECT station, CAST(ts AS DATE) AS d, AVG(srad) FILTER (WHERE hour(ts) <= 4) AS night_mean
    FROM hourly GROUP BY station, CAST(ts AS DATE)
), hq AS (                 -- ngày có bức xạ ban đêm > 20 W/m2: bỏ bức xạ cả ngày đó
    SELECT h.*, CASE WHEN n.night_mean > 20.0 THEN NULL ELSE h.srad END AS srad_q
    FROM hourly AS h LEFT JOIN srad_night AS n ON n.station = h.station AND n.d = CAST(h.ts AS DATE)
), f AS (
    SELECT station, region, ts,
        sm2, sm4, sm8, sm20,
        LAG(sm8, 24) OVER w0 AS sm8_lag24,
        LAG(sm8, 168) OVER w0 AS sm8_lag168,
        sm8 - LAG(sm8, 24) OVER w0 AS sm8_d24,
        CASE WHEN COUNT(sm8) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) >= 126 THEN AVG(sm8) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) END AS sm8_mean7d,
        CASE WHEN COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) >= 22 THEN SUM(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) END AS prcp_24h,
        CASE WHEN COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) >= 152 THEN SUM(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) END AS prcp_7d,
        COALESCE(LEAST(date_diff('hour', MAX(CASE WHEN prcp_mm >= 1.0 THEN ts END) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), ts), 720), CASE WHEN ROW_NUMBER() OVER w0 > 720 THEN 720 END) AS hours_since_rain,
        CASE WHEN COUNT(tair) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 71 PRECEDING AND CURRENT ROW) >= 54 THEN AVG(tair) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 71 PRECEDING AND CURRENT ROW) END AS tair_mean72h,
        CASE WHEN COUNT(rh) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) >= 18 THEN AVG(rh) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) END AS rh_mean24h,
        CASE WHEN COUNT(srad_q) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) >= 18 THEN AVG(srad_q) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) * 0.0864 END AS srad_24h_raw,
        CASE WHEN COUNT(wind_ms) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) >= 18 THEN AVG(wind_ms) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) END AS wind_mean24h,
        COALESCE(LEAST(date_diff('hour', MAX(CASE WHEN frozen8 THEN ts END) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), ts), 720), CASE WHEN ROW_NUMBER() OVER w0 > 720 THEN 720 END) AS hours_since_frozen,
        LEAD(sm8, 24) OVER w0 AS y_sm8_24h,
        LEAD(sm8, 72) OVER w0 AS y_sm8_72h,
        LEAD(sm8, 24) OVER w0 - sm8 AS y_d24,
        LEAD(sm8, 72) OVER w0 - sm8 AS y_d72,
        CASE WHEN COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) >= 22 THEN SUM(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING) END AS fut_prcp_24h,
        CASE WHEN COUNT(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 1 FOLLOWING AND 72 FOLLOWING) >= 65 THEN SUM(prcp_mm) OVER (PARTITION BY station ORDER BY ts ROWS BETWEEN 1 FOLLOWING AND 72 FOLLOWING) END AS fut_prcp_72h,
        frozen8 AS frozen_now,
        LEAD(frozen8, 24) OVER w0 AS y24_frozen,
        LEAD(frozen8, 72) OVER w0 AS y72_frozen,
        LEAD(sm8_filled, 24) OVER w0 AS y24_filled,
        LEAD(sm8_filled, 72) OVER w0 AS y72_filled
    FROM hq
    WINDOW w0 AS (PARTITION BY station ORDER BY ts)
)
SELECT station, CAST(ts AS DATE) AS date, ts AS ts_issue, region,
       * EXCLUDE (station, ts, region, srad_24h_raw),
       CASE WHEN srad_24h_raw > 36.0 THEN NULL ELSE srad_24h_raw END AS srad_24h   -- trần trời quang
FROM f
WHERE hour(ts) = 6            -- lọc 06:00 SAU KHI đã tính mọi cửa sổ trên dữ liệu giờ
ORDER BY station, ts;

-- [Q3a_srad] Kiểm tra bức xạ: số trạm × ngày bị bỏ vì bức xạ ban đêm, theo trạm
SELECT station, COUNT(*) AS n_days_night_srad
FROM (SELECT station, CAST(ts AS DATE) AS d, AVG(srad) FILTER (WHERE hour(ts) <= 4) AS night_mean
      FROM hourly GROUP BY station, CAST(ts AS DATE))
WHERE night_mean > 20.0 GROUP BY station ORDER BY n_days_night_srad DESC;

-- [Q3a_check] Số dòng 06:00 và tỷ lệ trống của từng cột
SELECT COUNT(*) AS n_rows, COUNT(DISTINCT station) AS n_stations, MIN(date) AS first_date, MAX(date) AS last_date,
       AVG(CASE WHEN sm2 IS NULL THEN 1.0 ELSE 0.0 END) AS sm2,
       AVG(CASE WHEN sm4 IS NULL THEN 1.0 ELSE 0.0 END) AS sm4,
       AVG(CASE WHEN sm8 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8,
       AVG(CASE WHEN sm20 IS NULL THEN 1.0 ELSE 0.0 END) AS sm20,
       AVG(CASE WHEN sm8_lag24 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_lag24,
       AVG(CASE WHEN sm8_lag168 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_lag168,
       AVG(CASE WHEN sm8_d24 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_d24,
       AVG(CASE WHEN sm8_mean7d IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_mean7d,
       AVG(CASE WHEN prcp_24h IS NULL THEN 1.0 ELSE 0.0 END) AS prcp_24h,
       AVG(CASE WHEN prcp_7d IS NULL THEN 1.0 ELSE 0.0 END) AS prcp_7d,
       AVG(CASE WHEN hours_since_rain IS NULL THEN 1.0 ELSE 0.0 END) AS hours_since_rain,
       AVG(CASE WHEN tair_mean72h IS NULL THEN 1.0 ELSE 0.0 END) AS tair_mean72h,
       AVG(CASE WHEN rh_mean24h IS NULL THEN 1.0 ELSE 0.0 END) AS rh_mean24h,
       AVG(CASE WHEN srad_24h IS NULL THEN 1.0 ELSE 0.0 END) AS srad_24h,
       AVG(CASE WHEN wind_mean24h IS NULL THEN 1.0 ELSE 0.0 END) AS wind_mean24h,
       AVG(CASE WHEN hours_since_frozen IS NULL THEN 1.0 ELSE 0.0 END) AS hours_since_frozen,
       AVG(CASE WHEN y_sm8_24h IS NULL THEN 1.0 ELSE 0.0 END) AS y_sm8_24h,
       AVG(CASE WHEN y_sm8_72h IS NULL THEN 1.0 ELSE 0.0 END) AS y_sm8_72h,
       AVG(CASE WHEN y_d24 IS NULL THEN 1.0 ELSE 0.0 END) AS y_d24,
       AVG(CASE WHEN y_d72 IS NULL THEN 1.0 ELSE 0.0 END) AS y_d72,
       AVG(CASE WHEN fut_prcp_24h IS NULL THEN 1.0 ELSE 0.0 END) AS fut_prcp_24h,
       AVG(CASE WHEN fut_prcp_72h IS NULL THEN 1.0 ELSE 0.0 END) AS fut_prcp_72h
FROM feat_raw;

-- [Q3b] Phễu lọc dòng theo tập (mỗi cột cộng dồn thêm một điều kiện)
WITH s AS (
    SELECT *, CASE WHEN year(ts_issue) BETWEEN 2019 AND 2022 THEN 'train' WHEN year(ts_issue) BETWEEN 2023 AND 2023 THEN 'val' WHEN year(ts_issue) BETWEEN 2024 AND 2024 THEN 'test' WHEN year(ts_issue) BETWEEN 2025 AND 2025 THEN 'extra' END AS split,
              CASE WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2019 AND 2022 THEN 'train' WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2023 AND 2023 THEN 'val' WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2024 AND 2024 THEN 'test' WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2025 AND 2025 THEN 'extra' END AS split_target
    FROM feat_raw
)
SELECT split, COUNT(*) AS rows_0600, COUNT(*) FILTER (WHERE sm8 IS NOT NULL) AS has_sm8_now, COUNT(*) FILTER (WHERE sm8 IS NOT NULL AND y_sm8_24h IS NOT NULL AND y_sm8_72h IS NOT NULL) AS has_targets, COUNT(*) FILTER (WHERE sm8 IS NOT NULL AND y_sm8_24h IS NOT NULL AND y_sm8_72h IS NOT NULL AND NOT COALESCE(frozen_now, FALSE) AND NOT COALESCE(y24_frozen, FALSE) AND NOT COALESCE(y72_frozen, FALSE)) AS not_frozen, COUNT(*) FILTER (WHERE sm8 IS NOT NULL AND y_sm8_24h IS NOT NULL AND y_sm8_72h IS NOT NULL AND NOT COALESCE(frozen_now, FALSE) AND NOT COALESCE(y24_frozen, FALSE) AND NOT COALESCE(y72_frozen, FALSE) AND split = split_target) AS embargo_ok
FROM s GROUP BY split;

-- [Q3c] Bảng đặc trưng cuối: gán split, áp mọi điều kiện lọc
CREATE OR REPLACE TABLE feat AS
WITH s AS (
    SELECT *, CASE WHEN year(ts_issue) BETWEEN 2019 AND 2022 THEN 'train' WHEN year(ts_issue) BETWEEN 2023 AND 2023 THEN 'val' WHEN year(ts_issue) BETWEEN 2024 AND 2024 THEN 'test' WHEN year(ts_issue) BETWEEN 2025 AND 2025 THEN 'extra' END AS split,
              CASE WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2019 AND 2022 THEN 'train' WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2023 AND 2023 THEN 'val' WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2024 AND 2024 THEN 'test' WHEN year(ts_issue + INTERVAL 72 HOUR) BETWEEN 2025 AND 2025 THEN 'extra' END AS split_target
    FROM feat_raw
)
, kept AS (SELECT * EXCLUDE (split_target) FROM s WHERE sm8 IS NOT NULL AND y_sm8_24h IS NOT NULL AND y_sm8_72h IS NOT NULL AND NOT COALESCE(frozen_now, FALSE) AND NOT COALESCE(y24_frozen, FALSE) AND NOT COALESCE(y72_frozen, FALSE) AND split = split_target)
SELECT station, date, ts_issue, region, split, sm2, sm4, sm8, sm20, sm8_lag24, sm8_lag168, sm8_d24, sm8_mean7d, prcp_24h, prcp_7d, hours_since_rain, tair_mean72h, rh_mean24h, srad_24h, wind_mean24h, hours_since_frozen, y_sm8_24h, y_sm8_72h, y_d24, y_d72, fut_prcp_24h, fut_prcp_72h, frozen_now, y24_frozen, y72_frozen, y24_filled, y72_filled
FROM kept ORDER BY station, date;

-- [Q3d] Số dòng, số trạm và khoảng ngày của từng tập
SELECT split, COUNT(*) AS n_rows, COUNT(DISTINCT station) AS n_stations, MIN(date) AS first_date, MAX(date) AS last_date
FROM feat GROUP BY split;

-- [Q3e] Số dòng theo trạm × tập
SELECT station, region, split, COUNT(*) AS n_rows FROM feat GROUP BY station, region, split;

-- [Q8a] Số liệu giờ của trạm kiểm tra (đủ dài để tính mọi cửa sổ)
SELECT ts, sm2, sm4, sm8, sm20, prcp_mm, tair, rh, srad, wind_ms, frozen8, sm8_filled
FROM hourly WHERE station = 2201 AND ts >= TIMESTAMP '2023-01-01' AND ts < TIMESTAMP '2023-07-01'
ORDER BY ts;

-- [Q8b] Cùng 10 ngày, lấy từ bảng đặc trưng SQL
SELECT ts_issue, sm2, sm4, sm8, sm20, sm8_lag24, sm8_lag168, sm8_d24, sm8_mean7d, prcp_24h, prcp_7d, hours_since_rain, tair_mean72h, rh_mean24h, srad_24h, wind_mean24h, hours_since_frozen, y_sm8_24h, y_sm8_72h, y_d24, y_d72, fut_prcp_24h, fut_prcp_72h
FROM feat_raw WHERE station = 2201 AND date BETWEEN DATE '2023-05-20' AND DATE '2023-05-29' ORDER BY ts_issue;

-- [Q9a] Trùng khoá (trạm, ngày)
SELECT COUNT(*) - COUNT(DISTINCT (station, date)) AS n_dup FROM feat;

-- [Q9b] Mục tiêu bị trống
SELECT COUNT(*) FILTER (WHERE y_sm8_24h IS NULL OR y_sm8_72h IS NULL OR y_d24 IS NULL OR y_d72 IS NULL) AS n FROM feat;

-- [Q9c] Nhỏ nhất / lớn nhất của từng đặc trưng
SELECT MIN(sm2) AS min_sm2, MAX(sm2) AS max_sm2, MIN(sm4) AS min_sm4, MAX(sm4) AS max_sm4, MIN(sm8) AS min_sm8, MAX(sm8) AS max_sm8, MIN(sm20) AS min_sm20, MAX(sm20) AS max_sm20, MIN(sm8_lag24) AS min_sm8_lag24, MAX(sm8_lag24) AS max_sm8_lag24, MIN(sm8_lag168) AS min_sm8_lag168, MAX(sm8_lag168) AS max_sm8_lag168, MIN(sm8_d24) AS min_sm8_d24, MAX(sm8_d24) AS max_sm8_d24, MIN(sm8_mean7d) AS min_sm8_mean7d, MAX(sm8_mean7d) AS max_sm8_mean7d, MIN(prcp_24h) AS min_prcp_24h, MAX(prcp_24h) AS max_prcp_24h, MIN(prcp_7d) AS min_prcp_7d, MAX(prcp_7d) AS max_prcp_7d, MIN(hours_since_rain) AS min_hours_since_rain, MAX(hours_since_rain) AS max_hours_since_rain, MIN(tair_mean72h) AS min_tair_mean72h, MAX(tair_mean72h) AS max_tair_mean72h, MIN(rh_mean24h) AS min_rh_mean24h, MAX(rh_mean24h) AS max_rh_mean24h, MIN(srad_24h) AS min_srad_24h, MAX(srad_24h) AS max_srad_24h, MIN(wind_mean24h) AS min_wind_mean24h, MAX(wind_mean24h) AS max_wind_mean24h, MIN(hours_since_frozen) AS min_hours_since_frozen, MAX(hours_since_frozen) AS max_hours_since_frozen FROM feat;

-- [Q9d] MAE của persistence theo tập (kiểm tra mục tiêu dịch đúng giờ)
SELECT split, AVG(ABS(y_sm8_24h - sm8)) AS mae_persistence_24h, AVG(ABS(y_sm8_72h - sm8)) AS mae_persistence_72h, COUNT(*) AS n
FROM feat GROUP BY split;

-- [Q9e] Ghi bảng đặc trưng ra parquet
COPY (SELECT * FROM feat ORDER BY station, date) TO 'data/processed/feat.parquet' (FORMAT PARQUET);

-- [Q9f] Đọc lại file vừa ghi
SELECT COUNT(*) AS n, COUNT(DISTINCT station) AS st FROM read_parquet('data/processed/feat.parquet');

-- [Q9g] Tỷ lệ trống của từng đặc trưng trong tập train
SELECT AVG(CASE WHEN sm2 IS NULL THEN 1.0 ELSE 0.0 END) AS sm2, AVG(CASE WHEN sm4 IS NULL THEN 1.0 ELSE 0.0 END) AS sm4, AVG(CASE WHEN sm8 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8, AVG(CASE WHEN sm20 IS NULL THEN 1.0 ELSE 0.0 END) AS sm20, AVG(CASE WHEN sm8_lag24 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_lag24, AVG(CASE WHEN sm8_lag168 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_lag168, AVG(CASE WHEN sm8_d24 IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_d24, AVG(CASE WHEN sm8_mean7d IS NULL THEN 1.0 ELSE 0.0 END) AS sm8_mean7d, AVG(CASE WHEN prcp_24h IS NULL THEN 1.0 ELSE 0.0 END) AS prcp_24h, AVG(CASE WHEN prcp_7d IS NULL THEN 1.0 ELSE 0.0 END) AS prcp_7d, AVG(CASE WHEN hours_since_rain IS NULL THEN 1.0 ELSE 0.0 END) AS hours_since_rain, AVG(CASE WHEN tair_mean72h IS NULL THEN 1.0 ELSE 0.0 END) AS tair_mean72h, AVG(CASE WHEN rh_mean24h IS NULL THEN 1.0 ELSE 0.0 END) AS rh_mean24h, AVG(CASE WHEN srad_24h IS NULL THEN 1.0 ELSE 0.0 END) AS srad_24h, AVG(CASE WHEN wind_mean24h IS NULL THEN 1.0 ELSE 0.0 END) AS wind_mean24h, AVG(CASE WHEN hours_since_frozen IS NULL THEN 1.0 ELSE 0.0 END) AS hours_since_frozen FROM feat WHERE split = 'train';

