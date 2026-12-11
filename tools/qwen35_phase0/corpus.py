#!/usr/bin/env python3
"""Prompts to fit a small text encoder on (docs/plans/QWEN35_ENCODER_PLAN.ja.md,
A.9): written from word lists with a fixed seed, in the shapes H3cApp's
prompts take - the three-part description (with and without lines of
dialogue in <d>...</d>, English and Japanese, kanji and kana), plain
English and plain Japanese.

    corpus.py <out dir> [count]

Writes <out dir>/<kind>_<number>.txt, one prompt each, and index.json
(name -> kind). The cases of cases.json are added as q0_<id>.txt (kind
"q0"): they are never fitted on, only measured.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

STYLES = ["Live-action, cinematic,", "Live-action,", "Live-action, documentary style,",
          "Anime style,", "3D animation,", "Stop-motion animation,", "Live-action, handheld,",
          "Black-and-white film,", "Watercolor animation,", "Live-action, natural light,"]
SHOTS = ["a medium shot frames", "a close-up shows", "a wide shot takes in", "a low-angle shot looks up at",
         "an over-the-shoulder shot follows", "a slow tracking shot follows", "a static shot holds on",
         "a high-angle shot looks down on", "a medium close-up frames", "a full shot shows"]
PEOPLE = [("a young baker", "she", "her"), ("an elderly fisherman", "he", "his"),
          ("a schoolgirl in a navy uniform", "she", "her"), ("a tired office worker", "he", "his"),
          ("a street musician with a worn guitar", "he", "his"), ("a nurse in pale blue scrubs", "she", "her"),
          ("a small boy in a yellow raincoat", "he", "his"), ("a potter with clay-stained hands", "she", "her"),
          ("a taxi driver in a white shirt", "he", "his"), ("a grandmother in a floral apron", "she", "her"),
          ("a mechanic in oil-stained overalls", "he", "his"), ("a florist arranging tulips", "she", "her"),
          ("a chef in a tall white hat", "he", "his"), ("a hiker with a red backpack", "she", "her"),
          ("a librarian with round glasses", "he", "his"), ("a dancer in a loose gray sweater", "she", "her"),
          ("a carpenter with a pencil behind one ear", "he", "his"), ("a painter in a paint-splattered smock", "she", "her"),
          ("a station attendant in a dark cap", "he", "his"), ("a barista with rolled-up sleeves", "she", "her"),
          ("a farmer in a straw hat", "he", "his"), ("a violinist in a black dress", "she", "her"),
          ("a courier on a folding bicycle", "he", "his"), ("a scientist in a white lab coat", "she", "her"),
          ("a boxer wrapping his hands", "he", "his"), ("a tea master in a plain kimono", "she", "her")]
THINGS = ["a tabby cat", "a Shiba Inu", "a red fox", "a paper lantern", "an old steam locomotive", "a wooden sailboat",
          "a crow on a power line", "a vending machine glowing at night", "a spinning pottery wheel", "a kettle on a gas stove",
          "a row of bicycles", "a koi pond", "a street tram", "a field of sunflowers", "a snow-covered pine",
          "a ceramic teapot", "a stack of old books", "a flock of pigeons", "a neon sign", "a small fishing boat"]
PLACES = ["in a warm, softly lit home kitchen", "on a rain-soaked city street at night", "in a quiet seaside village at dawn",
          "inside a crowded morning train", "in a sunlit pottery studio", "at a small harbor under gray clouds",
          "in a narrow alley lined with lanterns", "on a windy hilltop above the sea", "in a dim jazz bar",
          "at a mountain shrine in light snow", "in a school classroom after hours", "in a greenhouse full of ferns",
          "at a roadside noodle stall", "in a laundromat late at night", "on a wooden pier at sunset",
          "in a bamboo grove", "at a covered market", "in a repair garage", "on the roof of an apartment block",
          "in a hospital corridor", "beside a river in autumn", "in a bookshop with tall shelves",
          "at a bus stop in the rain", "in a field at harvest time", "in a small recording studio", "at a hot spring in winter"]
LOOKS = ["wearing a beige cardigan over a simple blouse", "in a heavy wool coat and a striped scarf",
         "with short dark hair tucked behind one ear", "with gray hair tied back", "wearing thick gloves and rubber boots",
         "in a faded denim jacket", "with a towel around the neck", "wearing a crisp white shirt with rolled sleeves",
         "in a long green raincoat", "with a silver watch on the left wrist", "wearing round wire glasses",
         "in a loose linen shirt", "with freckles and windblown hair", "wearing a dark apron dusted with flour"]
ACTIONS = ["pours hot tea into a small cup", "wipes the counter with a folded cloth", "ties a knot in a thick rope",
           "turns the pages of a notebook", "lifts a wooden crate onto a cart", "kneads a ball of dough",
           "opens a paper umbrella", "lights a candle with a long match", "tunes the strings of a guitar",
           "slices a ripe tomato", "waters a row of potted herbs", "pulls a tray of bread from the oven",
           "writes a few words on a postcard", "checks a pocket watch", "ladles soup into a lacquer bowl",
           "hangs a wet shirt on a line", "sharpens a kitchen knife", "feeds a handful of grain to the pigeons",
           "folds a paper crane", "fastens the buckle of a backpack", "sweeps fallen leaves into a pile",
           "stirs a pot with a wooden spoon", "locks the door of a small shop", "picks up a ringing telephone",
           "unrolls a large map on the table", "threads a needle"]
SECOND = ["then looks up and smiles", "then pauses and glances toward the window", "and sets it down carefully",
          "before turning toward the camera", "and nods slowly", "then steps back to look", "and takes a deep breath",
          "then wipes both hands on the apron", "and laughs quietly", "then walks out of frame to the left"]
CAMERA = ["The camera pushes in slowly", "The camera pans right at a steady pace", "The camera holds still",
          "The camera pulls back to reveal the room", "The camera tilts up with small amplitude",
          "The camera tracks alongside at walking speed", "The camera orbits a quarter turn", "The camera drifts left, handheld",
          "The camera cranes down toward the hands", "The camera follows from behind"]
LIGHT = ["as steam curls up in the warm light", "while rain streaks the glass behind", "as dust drifts through a shaft of sunlight",
         "under flickering fluorescent tubes", "as the last light fades outside", "while snow falls past the open door",
         "in the glow of a single hanging bulb", "as neon reflections ripple on the wet ground",
         "while leaves blow across the floor", "as morning fog lifts off the water"]
SOUNDS = ["A kettle hisses softly", "Rain drums on a tin roof", "Waves roll onto the shore", "A distant train rumbles past",
          "Cicadas buzz in the heat", "A clock ticks on the wall", "Footsteps echo on stone", "Wind rattles a loose shutter",
          "A radio plays faintly in another room", "Dishes clink in a sink", "A bicycle bell rings twice",
          "Charcoal crackles in a grill", "A crowd murmurs in the background", "Gulls cry overhead",
          "A sewing machine whirs", "Water drips into a bucket", "A dog barks far away", "Paper rustles"]
SOUNDS2 = ["beneath quiet room ambience", "over the low hum of traffic", "as a door creaks open", "and a chair scrapes on the floor",
           "while cups rattle on a tray", "under a steady breeze", "followed by a soft thud", "and the fabric of a sleeve brushes the table",
           "as a boat engine idles nearby", "while a faucet runs"]
MUSIC = ["N/A", "N/A", "N/A", "N/A", "A slow solo piano melody.", "Soft acoustic guitar, unhurried.",
         "A gentle string quartet.", "A quiet lo-fi beat."]
VOICES = ["with a soft, warm, slightly husky voice and an unhurried pace", "with a bright, clear voice and a quick pace",
          "with a deep, calm voice", "with a thin, shaky voice", "with a cheerful, loud voice",
          "with a low whisper", "with a gentle, even voice", "with a rough, gravelly voice and a slow pace"]
MANNER = ["says with a gentle smile", "says quietly", "calls out", "says, laughing", "mutters", "says firmly",
          "asks, tilting the head", "says without looking up", "announces", "replies after a pause"]
LINES_EN = ["Good morning! Your coffee is ready.", "Careful, it's still hot.", "I think the rain is finally stopping.",
            "Could you hand me that wrench?", "We should leave before it gets dark.", "This one took me three days to finish.",
            "I haven't seen you here in years.", "Hold the rope tight and don't let go.", "Dinner will be ready in ten minutes.",
            "Do you remember this song?", "Take the second street on the left.", "It was my grandfather's boat.",
            "Wait, you forgot your umbrella!", "Let's try that once more from the top.", "The last train leaves at midnight.",
            "Welcome, please come in.", "I'll be back before the snow melts.", "Listen. Can you hear the sea?",
            "Two tickets to the harbor, please.", "Thank you for coming all this way.", "Don't worry, I'll fix it by tomorrow.",
            "Look how much the garden has grown.", "Happy birthday, little one.", "No sugar for me, thanks.",
            "That's the best bread in the whole town.", "Are you sure this is the right road?"]
# (as written, in kana)
LINES_JA = [("熱いから気をつけてね", "あついからきをつけてね"), ("おはよう、今日は早いね", "おはよう、きょうははやいね"),
            ("雨が止んだら出かけよう", "あめがやんだらでかけよう"), ("もう少しで出来上がりますよ", "もうすこしでできあがりますよ"),
            ("この道をまっすぐ行ってください", "このみちをまっすぐいってください"), ("久しぶりだね、元気だった？", "ひさしぶりだね、げんきだった？"),
            ("お茶をもう一杯いかがですか", "おちゃをもういっぱいいかがですか"), ("終電は十二時ですよ", "しゅうでんはじゅうにじですよ"),
            ("ゆっくりでいいから、落とさないでね", "ゆっくりでいいから、おとさないでね"), ("明日の朝、駅で待っています", "あしたのあさ、えきでまっています"),
            ("いらっしゃいませ、どうぞ中へ", "いらっしゃいませ、どうぞなかへ"), ("海の音が聞こえる？", "うみのおとがきこえる？"),
            ("これは祖父の船なんです", "これはそふのふねなんです"), ("傘を忘れてますよ", "かさをわすれてますよ"),
            ("今年の桜は遅いね", "ことしのさくらはおそいね"), ("ありがとう、助かったよ", "ありがとう、たすかったよ"),
            ("晩ごはん、あと十分でできるよ", "ばんごはん、あとじゅっぷんでできるよ"), ("この歌、覚えてる？", "このうた、おぼえてる？"),
            ("寒いから窓を閉めてくれる？", "さむいからまどをしめてくれる？"), ("大丈夫、明日までに直します", "だいじょうぶ、あしたまでになおします"),
            ("お誕生日おめでとう", "おたんじょうびおめでとう"), ("切符を二枚ください", "きっぷをにまいください"),
            ("もう一度、最初からやってみよう", "もういちど、さいしょからやってみよう"), ("庭の花がきれいに咲いたね", "にわのはながきれいにさいたね"),
            ("暗くなる前に帰りましょう", "くらくなるまえにかえりましょう"), ("遠いところをありがとうございます", "とおいところをありがとうございます"),
            ("砂糖は入れないでください", "さとうはいれないでください"), ("ほら、雪が降ってきた", "ほら、ゆきがふってきた"),
            ("手を洗ってから食べなさい", "てをあらってからたべなさい"), ("写真を撮ってもいいですか", "しゃしんをとってもいいですか")]
JA_WHO = ["赤い傘をさした女性", "麦わら帽子の少年", "白い割烹着のおばあさん", "作業着の男性", "制服姿の高校生", "年老いた漁師",
          "眼鏡をかけた店主", "三毛猫", "柴犬", "着物姿の女性", "自転車に乗った郵便配達員", "ギターを抱えた青年",
          "小さな女の子", "白衣の研究者", "黒いコートの男"]
JA_WHERE = ["雨上がりの路地", "夕暮れの商店街", "雪の積もった神社の境内", "朝の漁港", "満員の電車の中", "古い喫茶店",
            "竹林の小道", "海の見える坂道", "夜のコンビニの前", "田んぼのあぜ道", "川沿いの桜並木", "屋上の物干し場",
            "湯気の立つ台所", "駅のホーム", "砂浜"]
JA_DO = ["ゆっくり歩いていく", "立ち止まって空を見上げる", "手を振りながら走ってくる", "湯のみにお茶を注ぐ", "本のページをめくる",
         "提灯に火を入れる", "洗濯物を干している", "カメラに向かって微笑む", "窓の外を眺めている", "包丁で野菜を刻む",
         "ベンチに腰かけて弁当を開ける", "落ち葉をほうきで掃く", "自動販売機で缶コーヒーを買う", "網を引き上げる", "折り紙で鶴を折る"]
JA_CAM = ["カメラは後ろから追いかける。", "カメラはゆっくり寄っていく。", "低い位置から見上げるように撮る。", "カメラは固定で、遠くから捉える。",
          "横から並走するように撮影する。", "手持ちカメラで、少し揺れながら近づく。", "俯瞰でゆっくり回り込む。", "", "", ""]
JA_MOOD = ["柔らかい朝の光が差し込んでいる。", "街灯の光が濡れた地面に反射している。", "遠くで電車の音が聞こえる。", "風が強く、木の葉が舞っている。",
           "湯気がゆっくり立ちのぼる。", "蝉の声が響いている。", "静かに雪が降り続いている。", "", "", ""]
EN_SHORT = ["{thing} in {place}.", "{who} {action} {where}.", "{who} {action}, {second}.",
            "A time-lapse of clouds over {thing}.", "{thing} at golden hour, shallow depth of field.",
            "{who}, {look}, {action} {where} {light}.", "Macro shot of {thing}, slow motion.",
            "{who} walks {where} while {sound}."]


def cap(text):
    return text[0].upper() + text[1:]


def lower(text):
    return text[0].lower() + text[1:]


def description(rng, line=None):
    who, pronoun, _ = rng.choice(PEOPLE)
    text = "[Shot 1] %s %s %s %s, %s. " % (rng.choice(STYLES), rng.choice(SHOTS), who, rng.choice(PLACES),
                                           rng.choice(LOOKS))
    if rng.random() < 0.5:
        text += "Nearby, %s sits in the background. " % rng.choice(THINGS)
    text += "%s %s %s. " % (cap(pronoun), rng.choice(ACTIONS), rng.choice(SECOND))
    text += "%s %s. " % (rng.choice(CAMERA), rng.choice(LIGHT))
    if line:
        speaker = "the %s" % who.split(" ", 1)[1].split(" with ")[0].split(" in ")[0]
        text += "%s %s (S1) %s: <d>%s</d> " % (cap(speaker), rng.choice(VOICES), rng.choice(MANNER), line)
        if rng.random() < 0.3:
            text += "After a moment, %s adds: <d>%s</d> " % (pronoun, rng.choice(
                ["[English] " + rng.choice(LINES_EN)] if line.startswith("[English]") else
                ["[Japanese] " + rng.choice(LINES_JA)[rng.randrange(2)]]))
    text += "%s %s." % (cap(pronoun), rng.choice(ACTIONS))
    sound = "%s %s. %s %s." % (rng.choice(SOUNDS), rng.choice(SOUNDS2), rng.choice(SOUNDS), rng.choice(SOUNDS2))
    return ("integrated_multimodal_description: %s\n\noverall_soundscape: %s\n\nnon_diegetic_music: %s"
            % (text, sound, rng.choice(MUSIC)))


def short_english(rng):
    who, _, _ = rng.choice(PEOPLE)
    return cap(rng.choice(EN_SHORT).format(
        thing=rng.choice(THINGS), place=rng.choice(PLACES)[3:], who=who, action=rng.choice(ACTIONS),
        where=rng.choice(PLACES), second=rng.choice(SECOND), look=rng.choice(LOOKS), light=rng.choice(LIGHT),
        sound=lower(rng.choice(SOUNDS))))


def japanese(rng, line=None):
    text = "%sで、%sが%s。" % (rng.choice(JA_WHERE), rng.choice(JA_WHO), rng.choice(JA_DO))
    text += rng.choice(JA_CAM) + rng.choice(JA_MOOD)
    if line:
        text += "%sが言う: <d>[Japanese] %s</d>" % (rng.choice(["その人", "彼女", "彼", "店主"]), line)
    return text


KINDS = [  # (kind, share, maker)
    ("en", 0.24, lambda rng: description(rng)),
    ("en_line", 0.18, lambda rng: description(rng, "[English] " + rng.choice(LINES_EN))),
    ("ja_line", 0.14, lambda rng: description(rng, "[Japanese] " + rng.choice(LINES_JA)[0])),
    ("kana_line", 0.10, lambda rng: description(rng, "[Japanese] " + rng.choice(LINES_JA)[1])),
    ("ja", 0.14, lambda rng: japanese(rng)),
    ("ja_ja_line", 0.08, lambda rng: japanese(rng, rng.choice(LINES_JA)[rng.randrange(2)])),
    ("short", 0.12, lambda rng: short_english(rng)),
]


def main():
    target = sys.argv[1]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 480
    os.makedirs(target, exist_ok=True)
    rng = random.Random(20261127)
    index, seen = {}, set()
    for kind, share, make in KINDS:
        number = 0
        while number < round(count * share):
            prompt = make(rng)
            if prompt in seen:
                continue
            seen.add(prompt)
            name = "%s_%04d" % (kind, number)
            open(os.path.join(target, name + ".txt"), "w", encoding="utf-8").write(prompt)
            index[name] = kind
            number += 1
    for case in json.load(open(os.path.join(HERE, "cases.json")))["cases"]:
        name = "q0_" + case["id"]
        open(os.path.join(target, name + ".txt"), "w", encoding="utf-8").write(case["prompt"])
        index[name] = "q0"
    json.dump(index, open(os.path.join(target, "index.json"), "w"), indent=1, sort_keys=True)
    kinds = sorted(set(index.values()))
    print(len(index), "prompts:", ", ".join("%s %d" % (kind, sum(1 for k in index.values() if k == kind))
                                           for kind in kinds))


if __name__ == "__main__":
    main()
