import re

# 读取文件
with open('web.bak/app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 定义 emoji 模式
emoji_pattern = re.compile('['
                           '\U0001F600-\U0001F64F'  # 表情符号
                           '\U0001F300-\U0001F5FF'  # 符号和象形文字
                           '\U0001F680-\U0001F6FF'  # 交通和地图符号
                           '\U0001F1E0-\U0001F1FF'  # 国旗
                           '\U00002702-\U000027B0'  # 杂项符号
                           '\U000024C2-\U0001F251'
                           ']+', flags=re.UNICODE)

# 替换 emoji 为文本
content = emoji_pattern.sub('', content)

# 写回文件
with open('web.bak\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Emoji 字符已移除')