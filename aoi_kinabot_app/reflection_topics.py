"""Thirty optional, human-written recording prompts; no model or network."""
import random

# Each row describes the same topic in English, Japanese and Chinese.
TOPICS = (
    ("What was one small moment you enjoyed today?", "今日、少しうれしかったのはどんな時ですか？", "今天有什么小事让你觉得开心？"),
    ("What did you notice on a recent walk?", "最近の散歩で何に気づきましたか？", "最近散步时，你注意到了什么？"),
    ("What is a meal you enjoy, and what do you like about it?", "好きな食事は何ですか？どんなところが好きですか？", "你喜欢吃什么？说说喜欢它的原因。"),
    ("What does a comfortable morning look like for you?", "心地よい朝は、どんな朝ですか？", "对你来说，一个舒服的早晨是什么样的？"),
    ("Tell me about a place where you like to spend time.", "ゆっくり過ごすのが好きな場所について話してください。", "说说一个你喜欢待着的地方。"),
    ("What is something you learned recently?", "最近知ったことを一つ教えてください。", "你最近学到了什么新东西？"),
    ("What are you looking forward to this week?", "今週、楽しみにしていることは何ですか？", "这周有什么值得你期待的事？"),
    ("Describe an object you like having nearby.", "身近に置いておきたい物について話してください。", "介绍一件你喜欢放在身边的物品。"),
    ("What kind of weather do you enjoy, and how do you spend that kind of day?", "好きな天気は何ですか？そんな日はどう過ごしますか？", "你喜欢什么天气？这样的日子你会怎么过？"),
    ("Tell me about a hobby you enjoy or would like to try.", "好きな趣味や、やってみたい趣味について話してください。", "说说你喜欢或想尝试的一种爱好。"),
    ("What is a book, film or story that stayed with you?", "印象に残っている本や映画、物語は何ですか？", "哪本书、哪部电影或哪个故事让你印象深刻？"),
    ("Describe a sound you enjoy hearing.", "聞くと心地よく感じる音について話してください。", "说说一种你喜欢听到的声音。"),
    ("What is a small thing that makes your home feel comfortable?", "家で心地よく過ごすために役立つ小さな物や工夫は何ですか？", "家里有什么小东西或小习惯让你感到舒服？"),
    ("Tell me about a season you enjoy.", "好きな季節について話してください。", "说说你喜欢的一个季节。"),
    ("If you had a free afternoon, how would you spend it?", "午後を自由に過ごせるなら、何をしたいですか？", "如果有一个自由的下午，你想怎么度过？"),
    ("What is something you made or fixed that you felt pleased with?", "作ったり直したりして、うれしかった物はありますか？", "你做过或修好过什么，让自己觉得挺满意？"),
    ("Describe a favorite part of your neighborhood without sharing an address.", "住所を出さずに、近所で好きなところについて話してください。", "不必说地址，聊聊你喜欢的街区一角。"),
    ("What is a useful tip you would share with someone?", "誰かに教えたい、ちょっと便利な知恵は何ですか？", "你有什么实用的小窍门想分享？"),
    ("What is a kind gesture you noticed recently?", "最近見かけた、親切な行動について話してください。", "最近你看到过什么善意的小举动？"),
    ("What is something ordinary that you find interesting?", "身近でありふれているけれど、面白いと感じるものは何ですか？", "有什么很平常的事，却让你觉得有意思？"),
    ("Tell me about a tradition you enjoy, if you would like to.", "よければ、好きな習慣や行事について話してください。", "如果愿意，说说你喜欢的一项习俗或传统。"),
    ("What would you like to learn how to do?", "これからできるようになりたいことは何ですか？", "你想学会做什么？"),
    ("Describe a trip or outing you enjoyed; it can be close to home.", "楽しかった旅行やお出かけについて話してください。近場でも大丈夫です。", "说说一次愉快的旅行或出门经历，附近也可以。"),
    ("What is something you like about your daily routine?", "毎日の習慣の中で、好きなことは何ですか？", "日常生活中，你喜欢哪一个固定的小环节？"),
    ("What do you enjoy doing on a quiet evening?", "静かな夜には、何をして過ごすのが好きですか？", "安静的晚上，你喜欢做什么？"),
    ("Tell me about a plant or animal you find interesting.", "興味のある植物や動物について話してください。", "说说一种让你感兴趣的植物或动物。"),
    ("What is a small task you would like to finish soon?", "近いうちに終わらせたい、小さな用事は何ですか？", "近期你想完成哪件小事？"),
    ("Describe something you enjoy sharing with other people.", "誰かと分かち合うのが好きなことについて話してください。", "有什么是你喜欢和别人分享的？"),
    ("If you could plan a simple enjoyable day, what would you include?", "気軽に楽しめる一日を計画するなら、何をしたいですか？", "如果安排简单又愉快的一天，你会做些什么？"),
    ("What would you like to remember about today?", "今日のことを一つ覚えておくなら、何にしますか？", "关于今天，你想记住什么？"),
)


def topic_text(index: int, language: str) -> str:
    column = {"English": 0, "日本語": 1, "中文": 2}.get(language, 0)
    return TOPICS[index][column]


def next_topic(previous=None, chooser=random.choice) -> int:
    return chooser([i for i in range(len(TOPICS)) if i != previous])
