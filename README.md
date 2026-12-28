# SUPER CURVE | USDJPY

## 日次監視
既存の GitHub Actions を毎日 05:00 JST に起動予定。実行時刻は遅れる場合があります。
FRED_API_KEY を使用し、FRED の DFII10、DGS2、SOFR と Yahoo Finance の JPY=X を個別に取得。
output/latest.json、latest.csv、dashboard.png を更新。観測日を併記し、取得失敗・未来日・
5暦日を超える古い観測は空欄にする。ドル円の土日付は除外。参考値は同時刻の終値を保証しない。

**旧OIS系列は使用禁止。** data/usd_ois_quotes.csv と data/jpy_ois_quotes.csv は日付・原本未確認。
output/ois_history.csv は監査用に凍結。旧スコア、判定、計算済み金利を研究や執行に使わない。
現行の公開処理は常に signal_valid=false、Regime=WITHHELD。中立を意味しない。
従来の売買判定は有効な金利データと再検証がそろうまで停止。欠測をゼロに補完しない。

## M0（非公開の研究用）
Python 3.11。依存関係は requirements.txt。試験は python -m unittest -v で実行。
研究用の実測値・結果は Git 管理外の非公開領域で扱う。定期処理への自動昇格なし。

    python m0.py /private/market.csv --source PROVIDER --out /private/new_run

入力の列（順不同）

    date,source,observed_utc,available_utc,quality,sofr_ois_2y_pct,tona_ois_2y_pct,usdjpy

date は YYYY-MM-DD、時刻は末尾 Z の ISO8601。共通取引日の同一UTC時点で観測した
SOFR・TONAの2年パーOIS（百分率、例 3.50）とドル円（円/ドル）を使用。
available_utc は3系列がすべて利用可能になった時刻。source は指定した原本識別子と一致、
quality は検証済み行のみ verified。原本、権限、単位、共通営業日、欠測・改訂履歴を提供側で
照合してから使用。列の自己申告だけでは出所を保証できない。補間・前日埋めをしない。
2021年1月から2025年9月30日までの同日対数変化を日米差の前日差に切片なしで回帰。
係数単位は金利差1パーセントポイント当たり。9月30日実勢を基準に固定係数で水準を復元。
2025年10月以降の各窓は標本外だけで構成。学習期間の同じ長さの累積残差の平均と
標本標準偏差で標準化。初期の窓不足は空欄。report.json は日次変化ゼロ対比の標本外R²、
日次残差RMSE（bp）、水準MAE・RMSE（円）、最新値。daily.csv は日別結果。
同日金利を使う説明力の評価であり、先行予測や取引損益の成績ではない。
