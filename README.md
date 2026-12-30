# linecodec

白黒の線画アニメーションを、画質を落とさずに圧縮する実験用コーデックです。「毎フレーム揺らぐ線画で、前フレームの情報はどこまで圧縮に効くのか」を調べるために作りました。実用の動画形式ではありません。

解説記事: [描き直しで揺らぐ線画アニメーションに、前フレームの情報はどこまで効くのか](https://zenn.dev/shiba_prog/articles/82286d608cbfba)(Zenn)

*Experimental lossless codec for grayscale line-art animation (context mixing + arithmetic coding).*

## 結果の要約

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

## 使い方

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

## 手がかりの段階(level)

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

- 色、音声、途中からの再生に対応していません。
- 線画GIF5本はすべてAIで生成した白黒16階調の素材です。人が描いたアニメーションで同じ結果になるかは確かめていません。GIF自体は同梱していないので、`results_gif.csv` の数値はこのリポジトリだけでは再現できません。
- 設定の調整には `albatross_glide` と `deer_walk` だけを使いました。
- ファイル形式は今後変わる可能性があります。大切なデータの保存には使わないでください。
- 壊れたファイルや細工されたファイルへの対策は不十分です。信頼できない `.lac` を開かないでください。

## 近い先行研究

S. M. Aghito, S. Forchhammer, [Efficient Coding of Shape and Transparency for Video Objects](https://backend.orbit.dtu.dk/ws/files/3841040/Aghito.pdf), IEEE Transactions on Image Processing, 2007. 手法の新規性は主張しません。

## AIの利用

コードの作成、測定の実行、文献の検索には Claude を、線画GIFの生成には Gemini を使いました。

## ライセンス

[MIT License](LICENSE)
