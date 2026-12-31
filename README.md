# linecodec

線画アニメーションを、画質を落とさずに圧縮する実験用コーデックです。白黒の第1版・第2版と、色つきの第3版があります。「毎フレーム揺らぐ線画で、前フレームの情報はどこまで圧縮に効くのか」を調べるために作り始めました。実用の動画形式ではありません。

解説記事(Zenn):

- 色つき(第3版): [色つきアニメの可逆圧縮を自作して、既存7形式と比べた](https://zenn.dev/shiba_prog/articles/0aa43184676ee5)
- 白黒(第1版と第2版): [描き直しで揺らぐ線画アニメーションに、前フレームの情報はどこまで効くのか](https://zenn.dev/shiba_prog/articles/82286d608cbfba)

*Experimental lossless codec for line-art animation, grayscale (v1, v2) and 24-bit RGB (v3). Context mixing + arithmetic coding.*

## どの版を使うか

記事の数値を再現できるように、3つの版をすべて残しています。各版の本体は独立した1ファイルで、ほかの版がなくても動きます。

| | 第1版 | 第2版 | 第3版 |
| --- | --- | --- | --- |
| 対象 | 白黒 | 白黒(第1版の改良) | 色つき |
| 本体 | `linecodec.py` | `linecodec_v2.py` | `linecodec_v3.py` |
| 測定 | `benchmark.py`、`ablation.py` | `compare_v2.py` | `measure_v3.py` |
| 素材作り | `make_clips.py` | `make_clips.py` | `make_color_clips.py` |
| テスト | `tests/test_roundtrip.py` | `tests/test_roundtrip_v2.py` | `tests/test_roundtrip_v3.py` |
| 圧縮ファイル | `.lac` | `.lac`(第1版と互換性なし) | `.lcc` |

白黒なら第2版、色つきなら第3版を使ってください。

## 第3版: 色つき(2026-12-31)

`linecodec_v3.py` は、第2版の考え方を24bit RGBの動画に広げた版です。

調整に使わなかった色つきアニメ5本のうち4本で、比べた既存7形式(JPEG XL、WebP、H.264、H.265、VP9、AV1、FFV1、いずれも可逆)の最小より小さくなりました。

| 素材(最終確認用) | 7形式の最小 | FLIF | 第3版 | 7形式との差 | FLIFとの差 |
| --- | --- | --- | --- | --- | --- |
| 料理(固定カメラ、ベタ塗り) | 156,066(WebP) | 128,193 | 58,568 | −62.5% | −54.3% |
| 踊る人物(ベタ塗り) | 406,894(WebP) | 230,717 | 184,267 | −54.7% | −20.1% |
| 花畑(細かい部品、色つきの線) | 3,088,888(WebP) | 2,162,843 | 2,066,748 | −33.1% | −4.4% |
| 雨の夜の街(光のにじみ) | 4,347,825(H.264) | 4,208,061 | 3,422,238 | −21.3% | −18.7% |
| 鳥の群れ(水彩風の雲が流れる) | 5,841,023(JPEG XL) | 5,804,762 | 5,953,492 | +1.9% | +2.6% |

単位はバイトです。各640x360、30枚。差の平均は、比率の幾何平均で、7形式の最小に対して −38.1%、FLIF に対して −21.9% です。

FLIF(動画モード)は、公開後に追加で測りました。素材ごとに8通りの設定を試し、いちばん小さい値を載せています。5本とも、ほかの7形式より小さくなりました。

- 水彩のような質感が画面全体で動く素材では、1枚ずつ圧縮する JPEG XL と、FLIF に負けました。
- 開発の出発点からの改善は、この5本では平均 −7.2% です(調整用6本では −18.2%)。
- メモリを約750 MB使います(うち計算用の表が約500 MB)。640x360、30枚の圧縮に、測定環境で約20秒〜5分かかりました(素材による)。復元も同じ計算をするため、再生しながらの復元には向きません。
- 踊る人物と花畑は、出発点の段階で一度測っています。調整には使っていません。
- 素材はすべてAIで生成したもので、同梱していません。

全結果は `results/results_v3.csv`、不採用の案を含む経過は `docs/experiments_v3.md` にあります。

    python tests/test_roundtrip_v3.py                    # 復元の一致を確認
    python measure_v3.py 連番PNGのフォルダー               # 手元の素材で容量を測る
    python make_color_clips.py                           # 調整用の自作素材 flat と grad を作る
    python linecodec_v3.py encode color_clips/flat.npy flat.lcc
    python linecodec_v3.py decode flat.lcc flat_out.npy

入力は `(フレーム数, 高さ, 幅, 3)` の8bit RGB配列(`.npy`)です。

## 第2版(2026-12-30)

`linecodec_v2.py` は、第1版の level 5 を土台に、予測の混ぜ方と手がかりを改良した版です。記事の数値を再現できるよう、第1版の `linecodec.py` はそのまま残しています。

調整に使わなかった線画GIF6本では、第1版より**平均10.6%**小さくなりました。

| 素材(最終確認用) | 第1版 | 第2版 | 増減 |
| --- | --- | --- | --- |
| トンボ | 116,540 | 108,050 | −7.3% |
| ワシ | 173,649 | 162,977 | −6.1% |
| 鳥の群れ | 282,492 | 264,656 | −6.3% |
| 歩く人物 | 51,595 | 43,227 | −16.2% |
| 揺れる木 | 632,332 | 605,282 | −4.3% |
| 波と船 | 354,051 | 276,260 | −22.0% |

単位はバイト、平均は比率の幾何平均です。

- 第1版の記事で使った生き物GIF5本の合計は、808 KB から 755 KB になりました(−6.6%)。
- 代わりに、圧縮時間は第1版の2.4〜2.8倍、計算用の表のメモリは約590 MBです。
- フレームごとに変わる粒ノイズの素材では、ほとんど縮みません(−0.1%)。
- 端数画素で横に流れる `panfrac` は 201,609 から 50,734 バイトになりました。ただし、この素材は濃さが21種類しかなく、予測しやすい作りです。256種類の濃さを使う別の横流れ素材では −44.1% でした。
- 最終確認用の6本も、完全に初見ではありません。生き物3本は第1版の測定で、残り3本は開発途中に一度測っています。調整には使っていません。

全結果は `results/results_v2.csv`、不採用の案を含む経過は `docs/experiments_v2.md` にあります。

    python tests/test_roundtrip_v2.py                    # 復元の一致を確認
    python compare_v2.py swim pan a.gif                  # 第1版と容量を比べる
    python linecodec_v2.py encode clips/swim.npy swim.lac
    python linecodec_v2.py decode swim.lac swim_out.npy

第2版の `.lac` は、第1版では開けません(逆も同じです)。

## 第1版の結果の要約

AIで生成した線画GIF5本の合計容量です(1 KB = 1,000バイト)。

| 方式 | 合計 |
| --- | --- |
| 元のGIF | 1,866 KB |
| JPEG XL(可逆、1枚ずつ) | 972 KB |
| linecodec、前フレームを使わない(level 0) | 903 KB |
| linecodec、既定(level 5) | 808 KB |

- 前フレームを使って減らせた容量は約10%でした。
- 「前フレームの線までの距離」を使う案(level 3)は、同数の普通の画素を足した対照(level 5)を上回りませんでした。
- 端数画素で横に流れる自作素材では、H.264の可逆モードより29%大きくなりました。

全測定結果は `results/` にあります。

## 第1版の使い方

Python 3.13 で動作を確認しました。

    pip install -r requirements.txt
    python tests/test_roundtrip.py      # 復元の一致を確認
    python make_clips.py                # 自作素材を clips/ に作る
    python linecodec.py encode clips/swim.npy swim.lac
    python linecodec.py decode swim.lac swim_out.npy

入力は `(フレーム数, 高さ, 幅)` の8bitグレースケール配列(`.npy`)です。

比較実験の再現(`benchmark.py` には ffmpeg も必要):

    python benchmark.py                 # 自作素材で既存形式と比較
    python benchmark.py a.gif b.gif     # 手元の白黒GIFで比較
    python ablation.py swim pan a.gif   # 手がかりごとの効果。ablation.csv に追記

## 第1版の手がかりの段階(level)

| level | 使う手がかり |
| --- | --- |
| 0 | 同じフレーム内の周囲の画素だけ |
| 1 | 0 + 前フレームの同じ位置とその上下左右 |
| 2 | 1 + 16x16画素ごとの動きの追跡(±7画素、整数画素のみ) |
| 3 | 2 + 前フレームのいちばん近い線までの距離と向き |
| 4 | 3 + 線のずれを隣の画素へ引き継ぎ、ずれを直した前フレーム |
| 5 | 2 + 前フレームの斜めと2画素先(4の対照版、既定) |
| 6 | 4と5の両方 |

## 制限

- 音声と途中からの再生に対応していません。色に対応しているのは第3版だけです。
- 素材は、AIで生成したものか、プログラムで描いたものです。線画GIFはすべてAIで生成しました(生き物5本は16階調、第2版で追加した5本は約200〜256階調)。人が描いたアニメーションで同じ結果になるかは確かめていません。GIF自体は同梱していないので、`results_gif.csv` と `results_v2.csv` のGIFの数値はこのリポジトリだけでは再現できません。
- 第1版の設定の調整には `albatross_glide` と `deer_walk` だけを使いました。第2版では、これに `rotating_gears`、`running_dog` と自作素材4本を加えました。
- ファイル形式は今後変わる可能性があります。大切なデータの保存には使わないでください。
- 壊れたファイルや細工されたファイルへの対策は不十分です。信頼できない `.lac` や `.lcc` を開かないでください。

## 近い先行研究

S. M. Aghito, S. Forchhammer, [Efficient Coding of Shape and Transparency for Video Objects](https://backend.orbit.dtu.dk/ws/files/3841040/Aghito.pdf), IEEE Transactions on Image Processing, 2007. 手法の新規性は主張しません。

## AIの利用

第1版のコードの作成、測定の実行、文献の検索には Claude を、線画GIFの生成には Gemini を使いました。第2版では、出発点の試作、評価方法の設計、差分の確認に Claude を、改良の実装と実験に Gemini(Antigravity)を使いました。第3版の分担も第2版と同じで、色つき素材の生成には Gemini を使いました。

## ライセンス

[MIT License](LICENSE)
