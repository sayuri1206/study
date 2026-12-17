### <卒業研究の説明>
背景：私自身が基本情報技術者試験を受験した際、シラバス改定などに伴う新出単語を十分に学べる教材が不足していることに問題意識を持ちました。日々更新されるIT技術の学習においては、正しい知識を迅速に提供することが求められるため、新たな学習教材には情報の「正確性」と対応の「即時性」を両立させることが不可欠であると考えています。  
目的：学習者が新出単語を効果的に学習できるようにすること  
方法：LLMを用いた問題作成(AQG)、自動採点・フィードバック評価を行うようにする  
成果の目標：システムを用いない場合と比較してシステムを用いることで素早く正確に学習教材を作成できるようにし、学習者がそのシステムを利用することによって新出単語の学習率が向上すること  

### <修士研究の説明>
背景：卒業研究の結果を踏まえて  
目的：学習者が新出単語を効果的に学習できるようにすること  
方法：LLMを用いた問題作成(AQG)、自動採点・フィードバック評価を行うようにする  
成果の目標：システムを用いない場合と比較してシステムを用いることで新出単語の学習率が向上すること  
1.新出単語から知識データベースを自動構築する手法（知識収集・構造化）  
2.知識データベースを利用した誤答候補・問題テンプレート生成手法（問題生成の前処理）  
3.学習履歴と知識データベースを利用した類題推薦・復習支援手法（適応的学習支援）  

### 研究計画：何をどうやってどこまで明らかにする。スケジュール、先行研究
<卒論>  
6月 LLMによる自動問題生成(AQG)  
7月 AQGの問題品質改善  
8月 フィードバック生成  
9月 UI作成  
10月 評価実験準備  
・問題が適切かどうか(AQG)  
・解説が分かりやすいか(フィードバック生成)  
・学習に役立つか  
11月 評価実験  
・システムを使用した場合と使用していない場合での対照実験  
12月 論文作成

<修士>  
新単語や学びたい単語の知識データベースを自動作成  
上記データベースから自動作問  
FPや簿記等他の資格への対応  
初等教育への対応　

# 使い方
### データ  
results_find_1.csv：すべてのデータ(用語,説明)  
data_list.csv：データのリスト(総個数,用語,...)  
testdata_60.csv：テストデータ(用語,説明)  

### データ取得  
GetWiki.py：手動収集時補助的利用  
extract_questions_before2019.py：基本情報技術者試験の過去問からデータ収集(環境移動が必要・光学文字認識OCRのため不完全、データにするには手動)  
extract_questions_after2023.py：基本情報技術者試験の過去問からデータ収集

### モデル
Qwen/Qwen2.5-7B-Instruct：ベースモデル  
qwen7b_lora_output_：AQGをファインチューニングしたモデル  
qwen7b_lora_output_fe_：feの過去問をファインチューニングしたモデル  

### ファインチューニング用問題生成  
all_part_.py：単語と説明のファイルかファインチューニング用問題生成(AQG)  
reviewed_json_to_alpaca.py：↑生成した問題(AQG)をalpaca形式のファンチューニングできるようよう整形  
count_alpaca_terms.py：↑の確認用  
fe_hand_nopict_csv_to_alpaca.py：基本情報技術者試験を整形したものをalpaca形式のファンチューニングできるようよう整形  
(1210)：wikipediaからtermの要約取得  
(1215)：wikipediaからtermの要約取得、取得できたものだけalpaca形式のファンチューニングできるようよう整形  
alpaca_mix：基本情報技術者試験の過去問とAQGを各185問ずつランダムに取得しalpaca形式のファンチューニングできるようよう整形  
train_qwen_lora.py：モデルのファインチューニングを行う  
Inference_.py：問題生成  
test_questions_.py：問題生成最終チェック用(評価)

### メモ  
[数値]  
・QwenのAQGの限界  
・top-P・temperatureの実験  
〇添削(評価)ファイルでの結果

[数値なし]  
・LLM内  
  few-shot  
  例の提示  
  systemprompt・userprompt  
〇人による評価
  

# file
2026/04/08
[20260408.pptx](https://github.com/user-attachments/files/28794144/20260408.pptx)

2026/04/17
[20260417.pptx](https://github.com/user-attachments/files/28794162/20260417.pptx)

2026/04/24
[20260424.pptx](https://github.com/user-attachments/files/28794172/20260424.pptx)

2026/05/01
[20260501.pptx](https://github.com/user-attachments/files/28794186/20260501.pptx)

2026/05/08
[20260508.pptx](https://github.com/user-attachments/files/28794203/20260508.pptx)

2026/05/15
[20260515.pptx](https://github.com/user-attachments/files/28794218/20260515.pptx)

2026/05/22
[20260522.pptx](https://github.com/user-attachments/files/28794231/20260522.pptx)

2026/05/29
[20260529.pptx](https://github.com/user-attachments/files/28794242/20260529.pptx)

2026/06/05
[20260605.pptx](https://github.com/user-attachments/files/28794260/20260605.pptx)  
基本情報技術者試験の過去問14年分から問題種類を精査  
**知識確認型**  
計算型  
図表確認型  
推論型  
状況判断型  
→知識確認型問題に対して問題生成を行う  
　他のドメインに対しても汎用性が高い
  
2026/06/12
[202606012.pptx](https://github.com/user-attachments/files/28862127/202606012.pptx)  
四者択一の自動問題作成(AQG)を行った  

次回までに行うこと：LLMにプロンプトを作成させる

2026/06/19
[202606019.pptx](https://github.com/user-attachments/files/29279141/202606019.pptx)  
LLM(ChatGPT)に基本情報技術者試験の過去問を読み込ませてAQGのプロンプトを作成した

few-shot：いくつか例を提示
基本情報技術者試験の過去問から知識問題の2パターン(単語→意味)(意味→単語)のプロンプトを作成

案  
問題生成を行うLLMを作成  
問題精査を行うLLMを作成  
→最終的に基本情報技術者試験の過去問を正しく選別できたかで定量的評価が可能  

2026/06/26  
[20260626.pptx](https://github.com/user-attachments/files/32940245/20260626.pptx)

2026/07/03  
[20260703.pptx](https://github.com/user-attachments/files/32940262/20260703.pptx)

2026/07/10  
[20260710.pptx](https://github.com/user-attachments/files/32940270/20260710.pptx)

2026/07/17  
[20260717.pptx](https://github.com/user-attachments/files/32940275/20260717.pptx)

2026/08/07  
[20260807.pptx](https://github.com/user-attachments/files/32940290/20260807.pptx)

2026/08/28  
[20260828.pptx](https://github.com/user-attachments/files/32940304/20260828.pptx)

2026/09/25  
[20260925.pptx](https://github.com/user-attachments/files/32940306/20260925.pptx)  
AQGからクレンジングしたデータを保存中  
→ファインチューニング予定  

検証内容  
1. ファインチューニングなし  
2. AQG(sim>0.6)で作成したデータを人でクレンジングしたデータ  
3. 1と同じ量の過去問(最新版から)  
4. 1：1で作成したデータ  

2026/10/02  
[20261002.pptx](https://github.com/user-attachments/files/32940992/20261002.pptx)  
継続してAQGからクレンジングしたデータを保存中

2026/10/09  
[20261009.pptx](https://github.com/user-attachments/files/33991807/20261009.pptx)  
中間発表練習  

2026/10/16  
中間発表練習  

2026/10/23  
[中間発表振り返り.pptx](https://github.com/user-attachments/files/33991823/default.pptx)  
中間発表質問回答  

2026/10/30  
reviewed_json_to_alpaca_1030.py  
整形前  
用語,要約,問題,A(文章),B(文章),C(文章),D(文章),答え(記号),説明,拒否か採用か,理由,jsonエラーかどうか,生出力,inputトークン数,outputトークン数,類似度  
整形後  
"instruction": "基本情報技術者試験の出題傾向を参考に、与えられた用語から4択問題を1問生成してください。問題文、選択肢A～D、正解を出力してください。",
“input”: “用語：[用語]",
“output”: “問題：[問題]\n
A. [A]\n
B. [B]\n
C. [C]\n
D. [D]\n
正解：[正解の記号の文章]"
<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/fc17246b-9a67-4f51-b5d4-d4f3e47e6256" />
16件に回答なしInference_0918.py
正解：
〇〇
3
文章が少し変わっている
7
(生生成が中国語)
4
？
1
意味があっていない
1

11件に回答なしInference_1103.py
(生生成が中国語)
文章が少し変わっている  

2026/11/6  
[20261106.pptx](https://github.com/user-attachments/files/34778087/20261106.pptx)  

2026/11/13  
[20261113.pptx](https://github.com/user-attachments/files/34778098/20261113.pptx)  
LLMのハイパーパラメータの検証  
temperature：ランダム性 
top-P：累積確率

結果  
temperatureは効果あり、top-pはそこまで効果が見られなかった  

次回  
systempromptの調整  
過去問のデータ整形  

2026/11/20  
[20261120.pptx](https://github.com/user-attachments/files/35121689/20261120.pptx)  
CBT方式：2023～2025年度　20問  
→PyMuPDFライブラリ 基本情報技術者試験の過去問と回答のpdfからデータを抽出可能  

2009～2019年度　　　　　　80問  
CBT方式の過去問のように抽出が不可能  
文字情報を持たない画像形式のPDF  
→OCR（光学文字認識）  
　画像から文章を起こす  

EasyOCRで認識されていない文字がある  

Q.過去問の抽出は卒論に関係ないので、手で抽出すれば良い？？  
A.ダウンロードしたものをgoogleドライブで保存、googleドキュメントで開く、メモにコピーペースト  

2026/11/27  
[20261127.pptx](https://github.com/user-attachments/files/35490837/20261127.pptx)  
CBT方式：2023～2025年度　20問  計54問  
2015～2019年度　　　　　　80問  計260問  

あと2年分？抽出してファインチューニング、添削(評価)ファイルで評価  
人での目視評価

fe_hand_nopict_csv_to_alpaca.pyで基本情報技術者試験の過去問を整形したものをalpaca形式のファンチューニングできるjsonに変換  
feの過去問をファインチューニングしたモデル：qwen7b_lora_output_fe_1202  

2026/12/04  
[20261204.pptx](https://github.com/user-attachments/files/35845617/20261204.pptx)  
"instruction": "基本情報技術者試験の出題傾向を参考に、与えられた用語から4択問題を1問生成してください。問題文、選択肢A～D、正解を出力してください。",  
“input”: “用語：[用語],説明[説明]?",  
“output”: “問題：[問題]\n  
A. [A]\n  
B. [B]\n  
C. [C]\n  
D. [D]\n  
2026年は学習させず、～2025で学習させて評価 2012~2025の432問
人で評価

AQGのinputは用語と説明であるのに対し
feのinputを用語にしてしまったことを発見  
257/432wikipediaAPIで自動抽出  

2026/12/11  
[20261211.pptx](https://github.com/user-attachments/files/36194441/20261211.pptx)  
論文記載内容  
実験サーバー  
基本情報技術者試験  
Sentence BERT  
LLM(大規模言語モデル)  
systemprompt・userprompt  
・推論時の技術(デコーディング)  
Temperature  
Top-p sampling  
・推論時の技術(プロンプト)  
few-shot  
In-context learning  
光学文字認識OCR
--------  
成果  
[数値]・QwenのAQGの限界・top-P・temperatureの実験〇添削(評価)ファイルでの結果  
[数値なし]〇人による評価  

先行研究との違いを明確化・各変更ごとに実験

feのwikipedia情報を400/432収集  
また、termをwikipediaAPIで取得できるように手動抽出
