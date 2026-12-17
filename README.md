# 空間AI・フィジカルAI超入門　ブラウザで動かす実習

『自分が撮った場所でロボットが動くまで。 空間AI・フィジカルAI超入門』の実習を、インストールなしでブラウザから試せるページです。

公開ページ：https://rsasaki0109.github.io/physical-ai-play/

| ページ | 本の部・節 | 内容 |
|---|---|---|
| `loop.html` | 第0部・4.1・4.2 | LiDARで地図を作り、経路を計画し、車輪を回す |
| `slam.html` | 第1部 | 二つの走査をICPで重ねる |
| `gnss.html` | 第2部 | 本の測位結果と、衛星の並び・雑音を変える練習 |
| `scene.html` | 第3部 | 写真から作った点群地図を見る |
| `drive.html` | 4.4 | 撮った部屋の地図の中で二輪ロボットを走らせる |
| `localize.html` | 4.5 | パーティクルフィルタで自分の位置を推定する |
| `learn.html` | 4.6 | 画像だけで走るネットをブラウザの中で学習させる |
| `legged.html` | 5.4・5.5 | MuJoCoでGo2とG1をホールで歩かせる |
| `pick.html` | 5.6 | 手付きのG1が机の上の箱を両手で挟んで持ち上げる |

計算はすべてブラウザの中で行います。第5部は本と同じMuJoCo 4.0.1（公式WebAssembly版）を使い、本と同じ条件なら本と同じ結果になります。第4部の二輪ロボットは、本のシミュレータの代わりに簡単な運動モデルを使うので、数値は本と少し違います。

ローカルで開くときは、このフォルダで `python3 -m http.server` を実行し、http://localhost:8000/ を開きます（ファイルを直接開くとデータを読めません）。

## データの作り方

`data/` は、本の実習ファイル（`books/physical-ai/examples`）に `tools/` の2本を置いて作りました。

- `site_maps.py sample-photos sample-hall OUT`：部屋とホールの点群地図を3 cm角に間引き、計画用の障害物、撮影位置、GNSSの結果、G1の歩行方策を書き出す。
- `site_robots.py MENAGERIE RLGYM OUT --faces 800`：MuJoCo Menagerie（rev `eea4c7431b63da8278b0ff31638e0b0e941cec0e`）の Unitree Go2 と手付きの G1（5.6）、unitree_rl_gym（`276801e46c5d433564f24658bac64f254b7d2d4b`）の G1 から、当たり判定用の凸包と軽くした見た目のメッシュを書き出す。

## 出典とライセンス

このサイトのコード（HTML、CSS、JavaScript、`tools/` のスクリプト）は MIT ライセンスです（`LICENSE`）。`data/` のファイルは、以下の配布元のデータやモデルから作ったもので、それぞれのライセンスに従います。

- 写真と距離画像：J. Sturm ほか「TUM RGB-D Benchmark」freiburg1_room、freiburg2_pioneer_360（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。`data/room-points.bin`、`data/hall-points.bin` と各JSONの点群・撮影位置は、これを本書のスクリプトで加工した改変物です。
- 衛星の観測データ：出典 国土地理院ウェブサイト（https://terras.gsi.go.jp/）。RTKLIBの試験データに含まれる電子基準点の観測データを使い、`data/gnss-replay.json` の測位結果は TechBookStudio 編集部が加工して作成しました。
- 機体モデル：MuJoCo Menagerie の Unitree Go2 と手付きの G1、unitree_rl_gym の G1 モデルと歩行方策（BSD-3-Clause, Copyright (c) Unitree Robotics）。全文は `data/robots/go2/LICENSE`、`data/robots/g1/LICENSE`、`data/robots/g1hands/LICENSE`、`data/LICENSE.unitree_rl_gym`。
- ライブラリ：MuJoCo（Apache-2.0、Google DeepMind）、three.js（MIT）。どちらも jsDelivr から読み込みます。
