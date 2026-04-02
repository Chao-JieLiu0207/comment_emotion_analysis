# ===================== 1. 环境与库导入 =====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import jieba.posseg as psg
import warnings
import sklearn
import joblib
warnings.filterwarnings("ignore")
#%matplotlib inline

# ===================== 2. 数据读取 =====================
path = 'E:/BaiduNetdiskDownload/Python的10个电商数分项目/电商产品评论数据情感分析'
reviews = pd.read_csv(path + '/reviews.csv')
print(reviews.shape)
reviews.head()

# ===================== 3. 评论去重 =====================
reviews = reviews[['content', 'content_type']].drop_duplicates()
content = reviews['content']
print(reviews.shape)

# ===================== 4. 数据清洗 =====================
# 去除英文、数字、品牌词、产品词
strinfo = re.compile('[0-9a-zA-Z]|京东|美的|电热水器|热水器')
content = content.apply(lambda x: strinfo.sub('', x))

# ===================== 5. 分词 + 词性标注 =====================
worker = lambda s: [(x.word, x.flag) for x in psg.cut(s)]
seg_word = content.apply(worker)

# 展开成DataFrame
n_word = seg_word.apply(lambda x: len(x))
n_content = [[x + 1] * y for x, y in zip(list(seg_word.index), list(n_word))]
index_content = sum(n_content, [])
seg_word = sum(seg_word, [])
word = [x[0] for x in seg_word]
nature = [x[1] for x in seg_word]
content_type = [[x] * y for x, y in zip(list(reviews['content_type']), list(n_word))]
content_type = sum(content_type, [])


result = pd.DataFrame({
    'index_content': index_content,
    'word': word,
    'nature': nature,
    'content_type': content_type
})

# ===================== 6. 去标点 + 去停用词 =====================
# 去标点
result = result[result['nature'] != 'x']

# 去停用词
stop_path = open(path + "/stoplist.txt", 'r', encoding='UTF-8')
stop = stop_path.readlines()
stop = [x.replace('\n', '') for x in stop]
word = list(set(word) - set(stop))
result = result[result['word'].isin(word)]

# 构造词语位置
n_word = list(result.groupby(by=['index_content'])['index_content'].count())
index_word = [list(np.arange(0, y)) for y in n_word]
index_word = sum(index_word, [])
result['index_word'] = index_word

# ===================== 7. 提取含名词的有效评论 =====================
ind = result[['n' in x for x in result['nature']]]['index_content'].unique()
result = result[[x in ind for x in result['index_content']]]

# ===================== 8. 保存分词结果 =====================
result.to_csv("./word.csv", index=False, encoding='utf-8')

# ===================== 9. 情感词典匹配 =====================
word = pd.read_csv("./word.csv")

# ===================== 7. 情感词典匹配（已修复报错） =====================
word = pd.read_csv("./word.csv")

# 读取情感词 —— 修复版
pos_comment = pd.read_csv(path + "/正面评价词语(中文).txt", header=None, encoding='utf-8')
neg_comment = pd.read_csv(path + "/负面评价词语(中文).txt", header=None, encoding='utf-8')
pos_emotion = pd.read_csv(path + "/正面情感词语(中文).txt", header=None, encoding='utf-8')
neg_emotion = pd.read_csv(path + "/负面情感词语(中文).txt", header=None, encoding='utf-8')

# 合并正负情感词
positive = set(pos_comment.iloc[:, 0]) | set(pos_emotion.iloc[:, 0])
negative = set(neg_comment.iloc[:, 0]) | set(neg_emotion.iloc[:, 0])
intersection = positive & negative
positive = list(positive - intersection)
negative = list(negative - intersection)

positive = pd.DataFrame({"word": positive, "weight": [1] * len(positive)})
negative = pd.DataFrame({"word": negative, "weight": [-1] * len(negative)})
posneg = pd.concat([positive, negative], ignore_index=True)

# 合并到分词表
data_posneg = posneg.merge(word, left_on='word', right_on='word', how='right')
data_posneg = data_posneg.sort_values(by=['index_content', 'index_word'])

# ===================== 10. 否定词修正情感 =====================
notdict = pd.read_csv(path + "/not.csv")
data_posneg['amend_weight'] = data_posneg['weight']
data_posneg['id'] = np.arange(len(data_posneg))
only_inclination = data_posneg.dropna().reset_index(drop=True)
index = only_inclination['id']

for i in np.arange(len(only_inclination)):
    review = data_posneg[data_posneg['index_content'] == only_inclination['index_content'][i]]
    review.index = np.arange(len(review))
    affective = only_inclination['index_word'][i]
    if affective == 1:
        ne = sum([i in notdict['term'] for i in review['word'][affective - 1]]) % 2
        if ne == 1:
            data_posneg.loc[index[i], 'amend_weight'] = -data_posneg.loc[index[i], 'weight']
    elif affective > 1:
        ne = sum([i in notdict['term'] for i in review['word'][[affective - 1, affective - 2]]]) % 2
        if ne == 1:
            data_posneg.loc[index[i], 'amend_weight'] = -data_posneg.loc[index[i], 'weight']

only_inclination = only_inclination.dropna()

# 计算每条评论情感总分
emotional_value = only_inclination.groupby(['index_content'], as_index=False)['amend_weight'].sum()
emotional_value = emotional_value[emotional_value['amend_weight'] != 0]

# 判定正负
emotional_value['a_type'] = ''
emotional_value.loc[emotional_value['amend_weight'] > 0, 'a_type'] = 'pos'
emotional_value.loc[emotional_value['amend_weight'] < 0, 'a_type'] = 'neg'

# ===================== 11. 准确率评估 =====================
result = emotional_value.merge(word, on='index_content', how='left')
result = result[['index_content', 'content_type', 'a_type']].drop_duplicates()

# 混淆矩阵
confusion_matrix = pd.crosstab(result['content_type'], result['a_type'], margins=True)
print(confusion_matrix)
acc = (confusion_matrix.iat[0, 0] + confusion_matrix.iat[1, 1]) / confusion_matrix.iat[2, 2]
print("情感词典准确率：", acc)

# ===================== 12. 提取正负评论集 =====================
ind_pos = list(emotional_value[emotional_value['a_type'] == 'pos']['index_content'])
ind_neg = list(emotional_value[emotional_value['a_type'] == 'neg']['index_content'])
posdata = word[[i in ind_pos for i in word['index_content']]]
negdata = word[[i in ind_neg for i in word['index_content']]]

posdata.to_csv("./posdata.csv", index=False, encoding='utf-8')
negdata.to_csv("./negdata.csv", index=False, encoding='utf-8')

# ===================== 13. 机器学习情感预测（LinearSVC） =====================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 标签映射
reviews['content_type'] = reviews['content_type'].map(lambda x: 1.0 if x == 'pos' else 0.0)

# 划分数据集
train_X, valid_X, train_y, valid_y = train_test_split(
    reviews['content'], reviews['content_type'], test_size=0.2, random_state=42
)

# TF-IDF向量化
model_tfidf = TfidfVectorizer(min_df=5, max_features=5000, ngram_range=(1, 3), use_idf=True)
model_tfidf.fit(train_X)
train_vec = model_tfidf.transform(train_X)
valid_vec = model_tfidf.transform(valid_X)

# 模型训练
model_SVC = LinearSVC()
clf = CalibratedClassifierCV(model_SVC)
clf.fit(train_vec, train_y)

# 预测与评估
pre_valid = clf.predict(valid_vec)
score = accuracy_score(pre_valid, valid_y)
print("LinearSVC 准确率：", score)

# ===================== 14. LDA主题挖掘 =====================
from gensim import corpora, models
import itertools

# 构建词典与语料
pos_dict = corpora.Dictionary([[i] for i in posdata['word']])
neg_dict = corpora.Dictionary([[i] for i in negdata['word']])
pos_corpus = [pos_dict.doc2bow(j) for j in [[i] for i in posdata['word']]]
neg_corpus = [neg_dict.doc2bow(j) for j in [[i] for i in negdata['word']]]

# 余弦相似度
def cos(vector1, vector2):
    dot_product = 0.0
    normA = 0.0
    normB = 0.0
    for a, b in zip(vector1, vector2):
        dot_product += a * b
        normA += a ** 2
        normB += b ** 2
    if normA == 0.0 or normB == 0.0:
        return None
    else:
        return dot_product / ((normA * normB) ** 0.5)

# 主题数寻优
def lda_k(x_corpus, x_dict):
    mean_similarity = [1]
    for i in np.arange(2, 11):
        lda = models.LdaModel(x_corpus, num_topics=i, id2word=x_dict)
        term = lda.show_topics(num_words=50)
        top_word = []
        for k in np.arange(i):
            top_word.append(re.findall(r'"(.*?)"', term[k][1]))
        word = sum(top_word, [])
        unique_word = set(word)
        mat = []
        for j in np.arange(i):
            top_w = top_word[j]
            mat.append(tuple([top_w.count(k) for k in unique_word]))
        p = list(itertools.permutations(list(np.arange(i)), 2))
        l = len(p)
        top_similarity = []
        for w in np.arange(l):
            vector1 = mat[p[w][0]]
            vector2 = mat[p[w][1]]
            top_similarity.append(cos(vector1, vector2))
        mean_similarity.append(sum(top_similarity) / l)
    return mean_similarity

pos_k = lda_k(pos_corpus, pos_dict)
neg_k = lda_k(neg_corpus, neg_dict)

# LDA主题分析（最优3主题）
pos_lda = models.LdaModel(pos_corpus, num_topics=3, id2word=pos_dict)
neg_lda = models.LdaModel(neg_corpus, num_topics=3, id2word=neg_dict)

print("正面评论主题：")
for t in pos_lda.print_topics(num_words=10):
    print(t)

print("\n负面评论主题：")
for t in neg_lda.print_topics(num_words=10):
    print(t)

# ===================== 词云图 + LDA 主题可视化 =====================
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
matplotlib.rcParams['axes.unicode_minus'] = False

# ======================================
# 1. 正面评论词云
# ======================================
pos_words = " ".join(posdata['word'].astype(str))
wc_pos = WordCloud(
    width=1000, height=600,
    background_color='white',
    font_path='msyh.ttc',  # Windows 微软雅黑
    max_words=150
).generate(pos_words)

plt.figure(figsize=(12,6))
plt.imshow(wc_pos, interpolation='bilinear')
plt.axis('off')
plt.title('正面评论词云', fontsize=20)
plt.tight_layout()
wc_pos.to_file("正面评论词云.png")
plt.show()

# ======================================
# 2. 负面评论词云
# ======================================
neg_words = " ".join(negdata['word'].astype(str))
wc_neg = WordCloud(
    width=1000, height=600,
    background_color='white',
    font_path='msyh.ttc',
    max_words=150
).generate(neg_words)

plt.figure(figsize=(12,6))
plt.imshow(wc_neg, interpolation='bilinear')
plt.axis('off')
plt.title('负面评论词云', fontsize=20)
plt.tight_layout()
wc_neg.to_file("负面评论词云.png")
plt.show()

# ======================================
# 3. LDA 主题分析（完整版 + 自动输出主题关键词）
# ======================================
from gensim import corpora, models

# 构建词典
pos_dict = corpora.Dictionary([[w] for w in posdata['word'] if str(w) != 'nan'])
neg_dict = corpora.Dictionary([[w] for w in negdata['word'] if str(w) != 'nan'])

pos_corpus = [pos_dict.doc2bow([w]) for w in posdata['word'] if str(w) != 'nan']
neg_corpus = [neg_dict.doc2bow([w]) for w in negdata['word'] if str(w) != 'nan']

# LDA 训练（3个主题）
pos_lda = models.LdaModel(pos_corpus, num_topics=3, id2word=pos_dict, random_state=42)
neg_lda = models.LdaModel(neg_corpus, num_topics=3, id2word=neg_dict, random_state=42)

# ======================================
# 4. 输出清晰主题
# ======================================
print("\n" + "="*60)
print("LDA 正面评论 3 大核心主题（关键词+权重）")
print("="*60)
for i, topic in pos_lda.print_topics(num_words=15):
    print(f"\n【正面主题 {i+1}】")
    print(topic)

print("\n" + "="*60)
print("LDA 负面评论 3 大核心主题（关键词+权重）")
print("="*60)
for i, topic in neg_lda.print_topics(num_words=15):
    print(f"\n【负面主题 {i+1}】")
    print(topic)

