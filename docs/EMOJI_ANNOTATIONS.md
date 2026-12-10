> **適用範囲（フォーク版の注記）**: 絵文字スタイル制御は v1〜v4（レガシー経路）のチェックポイント対象です。v5 のテキスト内制御はインラインタグ（`[...]` と `<whisper>` 等の scoped tags）で行います。v5 のタグ記述は [docs/inference.md](inference.md) と [docs/tags.csv](tags.csv) を参照してください。Gradio 推論タブではckpt選択に連動してこの機構のUIが切り替わります（v1〜v4ckpt=絵文字パレット表示、v5ckpt=パレット非表示でv5パネルのインラインタグへ誘導。v2.70 の表示ゲーティング）。

In this model, you can control sound effects, speaking styles, and emotional expressions in the audio by inserting the following emojis into your input text. You can also emphasize the effect by using the same emoji multiple times.

While the emoji control is not perfect, mastering it will allow you to synthesize a wide variety of voices, so please give it a try!

| 絵文字 (Emoji) | 表す意味・感情・スタイル | Meaning / Emotion / Style |
| --- | --- | --- |
| 👂 | 囁き、耳元の音 | Whisper, sounds close to the ear |
| 😮‍💨 | 吐息、溜息、寝息 | Breath, sigh, sleeping breath |
| ⏸️ | 間、沈黙 | Pause, silence |
| 🤭 | 笑い（くすくす、含み笑いなど） | Chuckle, giggle, suppressed laugh |
| 🥵 | 喘ぎ、うめき声、唸り声 | Panting, moan, groan |
| 📢 | エコー、リバーブ | Echo, reverb |
| 😏 | からかうように、甘えるように | Teasing, playfully sweet / coaxing |
| 🥺 | 声を震わせながら、自信のなさげに | Trembling voice, timidly / uncertainly |
| 🌬️ | 息切れ、荒い息遣い、呼吸音 | Shortness of breath, heavy breathing |
| 😮 | 息をのむ | Gasp |
| 👅 | 舐める音、咀嚼音、水音 | Licking sound, chewing sound, wet sound |
| 💋 | リップノイズ | Lip smack / lip noise |
| 🫶 | 優しく | Gently, tenderly |
| 😭 | 嗚咽、泣き声、悲しみ | Sobbing, crying, sorrowfully / sadly |
| 😱 | 悲鳴、叫び、絶叫 | Scream, shout, shriek |
| 😪 | 眠そうに、気だるげに | Sleepily, sluggishly / languidly |
| 😴 | 寝言、いびき | Sleep talking, snoring |
| ⏩ | 早口、一気にまくしたてる、急いで | Fast-speaking, rapid-fire, hurriedly |
| 📞 | 電話越し、スピーカー越しのような音 | Over the phone, through a speaker |
| 🐢 | ゆっくりと | Slowly |
| 🥤 | 唾を飲み込む音 | Gulp, swallowing sound |
| 🤧 | 咳き込み、鼻をすする、くしゃみ、咳払い | Coughing, sniffling, sneeze, clearing throat |
| 😒 | 舌打ち | Tutting, clicking tongue |
| 😰 | 慌てて、動揺、緊張、どもり | Panicked, agitated, nervous, stuttering |
| 😆 | 喜びながら | Joyfully, happily |
| 💥 | 勢いよく、勢いに任せて | With force / momentum, forcefully |
| 😠 | 怒り、不満げに、拗ねながら | Angry, displeased, sulking |
| 😲 | 驚き、感嘆 | Surprise, awe / exclamation |
| 🥱 | あくび | Yawn |
| 😖 | 苦しげに | Painfully, agonizingly |
| 😟 | 心配そうに | Anxiously, worriedly |
| 🫣 | 恥ずかしそうに、照れながら | Shyly, bashfully |
| 🙄 | 呆れたように | Exasperatedly, rolling eyes |
| 😊 | 楽しげに、嬉しそうに | Cheerfully, gladly |
| 😎 | 得意げに、自信ありげに | Confidently, proudly |
| 👌 | 相槌、頷く音 | Backchanneling, sound of agreement |
| 🙏 | 懇願するように | Pleadingly, begging |
| 🥴 | 酔っ払って | Drunkenly |
| 🎵 | 鼻歌 | Humming |
| 🤐 | 口を塞がれて | Muffled (mouth covered) |
| 😌 | 安堵、満足げに | Relieved, contentedly |
| 🤔 | 疑問の声 | Questioning voice, wondering |
| 💪 | 力を込めて、力強く | With effort, strongly |
| 👃 | 匂いを嗅ぐ音 | Sniffing / smelling sound |
| 📖 | ナレーション、独白、モノローグ | Narration, monologue |
