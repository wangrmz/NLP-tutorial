import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import get_dataloader
from tokenizer import ChineseTokenizer, EnglishTokenizer
import config
from model import TranslationModel


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    total_loss = 0
    model.train()
    for inputs, targets in tqdm(dataloader, desc='训练'):
        encoder_inputs = inputs.to(device)  # inputs.shape: [batch_size, src_seq_len]
        targets = targets.to(device)  # targets.shape: [batch_size, tgt_seq_len]
        # 切片：去掉句子末尾的填充（eos）
        decoder_inputs = targets[:, :-1]  # decoder_inputs.shape: [batch_size, seq_len]
        # 切片：去掉句子开头的填充（sos）
        decoder_targets = targets[:, 1:]  # decoder_targets.shape: [batch_size, seq_len]
        # 前向传播 :forward方法直接编码，解码
        # 需要构造填充掩码，bool类型，
        src_pad_mask = (encoder_inputs == model.zh_embedding.padding_idx)
        # 生成因果掩码，直接获取目标序列的长度
        tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_inputs.shape[1])
        decoder_outputs = model(encoder_inputs, decoder_inputs, src_pad_mask, tgt_mask)
        # decoder_outputs.shape: [batch_size, seq_len, en_vocab_size]
        '''
        为什么要 reshape?
这行代码的 reshape 操作是为了匹配 PyTorch 的 CrossEntropyLoss 损失函数的输入要求。
具体原因:
decoder_outputs 的原始形状: [batch_size, seq_len, en_vocab_size]
这是模型对每个位置、每个样本的词汇表概率分布
decoder_targets 的原始形状: [batch_size, seq_len]
这是每个位置的真实目标词索引
CrossEntropyLoss 的要求:
输入 (predictions): 必须是 2D 张量,形状为 [N, C],其中 N 是样本数,C 是类别数(词汇表大小)
目标 (targets): 必须是 1D 张量,形状为 [N],包含每个样本的真实类别索引

# 将 [batch_size, seq_len, en_vocab_size] 重塑为 [batch_size * seq_len, en_vocab_size]
decoder_outputs.reshape(-1, decoder_outputs.shape[-1])

# 将 [batch_size, seq_len] 重塑为 [batch_size * seq_len]
decoder_targets.reshape(-1)

效果: 把 batch 中所有样本的所有时间步都"展平",视为独立的预测任务。这样:
每个时间步的预测都被当作一个独立的分类问题
可以一次性计算所有位置的损失
-1 表示自动计算该维度的大小
举个例子:
假设 batch_size=32, seq_len=10, en_vocab_size=5000:
reshape 前: decoder_outputs 形状为 [32, 10, 5000]
reshape 后: 形状变为 [320, 5000] (32×10=320 个预测)
targets 从 [32, 10] 变为 [320]
这样就能正确计算交叉熵损失了!

        '''
        loss = loss_fn(decoder_outputs.reshape(-1, decoder_outputs.shape[-1]), decoder_targets.reshape(-1))

        # 反向传播
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    # 1. 设备
    # 1. 确定设备
    if torch.backends.mps.is_available():
        device = torch.device("mps")  # macOS Apple Silicon
        print("使用 MPS 设备 (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")  # NVIDIA GPU
        print("使用 CUDA 设备")
    else:
        device = torch.device("cpu")  # CPU
        print("使用 CPU 设备")
    # 2. 数据
    dataloader = get_dataloader()
    # 3. 分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.MODELS_DIR / 'en_vocab.txt')
    # 4. 模型
    model = TranslationModel(zh_tokenizer.vocab_size, en_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.pad_token_index).to(device)
    # 5. 损失函数
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_index)
    # 6. 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    # 7. TensorBoard Writer
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')
    for epoch in range(1, config.EPOCHS + 1):
        print(f'========== Epoch {epoch} ==========')
        loss = train_one_epoch(model, dataloader, loss_fn, optimizer, device)
        print(f'Loss: {loss:.4f}')

        # 记录到Tensorboard
        writer.add_scalar('Loss', loss, epoch)

        # 保存模型
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), config.MODELS_DIR / 'best.pt')
            print('保存模型')

    writer.close()


if __name__ == '__main__':
    train()
