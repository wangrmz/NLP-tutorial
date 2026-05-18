from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from tqdm import tqdm

# 基础分词器类
class BaseTokenizer:
    """
    基础分词器类，提供通用的词汇表管理和编码解码功能
    支持特殊token：未知词、填充符、开始符、结束符
    """
    
    # 特殊token定义
    unk_token = '<unk>'   # 未知词标记，用于处理词汇表中不存在的词
    pad_token = '<pad>'   # 填充标记，用于序列对齐时的填充
    sos_token = '<sos>'   # 开始标记 (Start Of Sequence)，标识序列的开始
    eos_token = '<eos>'   # 结束标记 (End Of Sequence)，标识序列的结束

    def __init__(self, vocab_list):
        """
        初始化分词器
        
        Args:
            vocab_list: 词汇表列表，包含所有已知词汇和特殊token
        """
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)  # 词汇表大小
        
        # 构建词到索引和索引到词的映射字典
        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}

        # 预计算特殊token的索引，提高访问效率
        self.unk_token_index = self.word2index[self.unk_token]
        self.pad_token_index = self.word2index[self.pad_token]
        self.sos_token_index = self.word2index[self.sos_token]
        self.eos_token_index = self.word2index[self.eos_token]

    @classmethod
    def tokenize(cls, text) -> list[str]:
        """
        将文本分词为token列表（抽象方法，由子类实现）
        
        Args:
            text: 输入文本字符串
            
        Returns:
            分词后的token列表
        """
        # 交给子类去实现具体的分词逻辑
        pass

    # 编码：将文本转换为索引序列
    def encode(self, text, add_sos_eos=False):
        """
        将文本编码为索引序列
            
        Args:
            text: 输入文本字符串
            add_sos_eos: 是否在序列前后添加开始和结束标记
                
        Returns:
            编码后的索引列表
        """
        tokens = self.tokenize(text)  # 首先进行分词
    
        if add_sos_eos:
            # 在token序列前后添加开始和结束标记
            tokens = [self.sos_token] + tokens + [self.eos_token]
    
        # 将每个token转换为对应的索引，未知词使用unk_token_index
        return [self.word2index.get(token, self.unk_token_index) for token in tokens]

    @classmethod
    def build_vocab(cls, sentences, vocab_path):
        """
        从句子集合中构建词汇表并保存到文件
        
        Args:
            sentences: 句子列表，用于统计词汇
            vocab_path: 词汇表保存路径
        """
        vocab_set = set()  # 使用集合避免重复词汇
        
        # 遍历所有句子，收集所有出现的token
        for sentence in tqdm(sentences, desc="构建词表"):
            vocab_set.update(cls.tokenize(sentence))

        # 构建词汇表列表：特殊token在前，其余token按出现顺序排列
        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + \
                    [token for token in vocab_set if token.strip() != '']
        print(f'词表大小:{len(vocab_list)}')

        # 保存词汇表到文件，每行一个token
        with open(vocab_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(vocab_list))

    @classmethod
    def from_vocab(cls, vocab_path):
        """
        从已保存的词汇表文件加载分词器
        
        Args:
            vocab_path: 词汇表文件路径
            
        Returns:
            初始化的分词器实例
        """
        # 读取词汇表文件，每行一个token
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)

# 中文分词器
class ChineseTokenizer(BaseTokenizer):
    """
    中文分词器，采用字符级别的分词方式
    适用于中文文本处理，将每个汉字作为独立的token
    """
    
    @classmethod
    def tokenize(cls, text) -> list[str]:
        """
        中文字符级分词
        
        Args:
            text: 中文文本
            
        Returns:
            字符列表，每个汉字作为一个token
        """
        return list(text)  # 按照字符切分

# 英文分词器
class EnglishTokenizer(BaseTokenizer):
    """
    英文分词器，使用NLTK的TreebankWordTokenizer进行分词
    支持英文文本的标准分词和重新组合
    """
    # 需要定义类属性
    # 初始化分词器和反分词器实例
    tokenizer = TreebankWordTokenizer()      # 用于将文本分词为token列表
    detokenizer = TreebankWordDetokenizer()  # 用于将token列表重新组合为文本

    @classmethod
    def tokenize(cls, text) -> list[str]:
        """
        英文文本分词
        
        Args:
            text: 英文文本字符串
            
        Returns:
            分词后的token列表
        """
        return cls.tokenizer.tokenize(text)

    # 解码：将索引序列解码为原始文本
    def decode(self, indexes):
        """
        将索引序列解码为原始文本
        
        Args:
            indexes: 索引列表
            
        Returns:
            解码后的文本字符串
        """
        # 根据索引获取对应的token
        tokens = [self.index2word[index] for index in indexes]
        # 使用反分词器将token列表重新组合为自然文本
        return self.detokenizer.detokenize(tokens)


if __name__ == '__main__':
    """
    测试代码：演示英文分词器的基本用法
    """
    # 创建分词器和反分词器实例
    tokenizer = TreebankWordTokenizer()
    detokenizer = TreebankWordDetokenizer()
    
    # 测试分词功能
    word_list = tokenizer.tokenize(
        'On a $50,000 mortgage of 30 years at 8 percent, the monthly payment would be $366.88.')
    print("分词结果:", word_list)
    
    # 测试反分词功能
    print("重组文本:", detokenizer.detokenize(word_list))
