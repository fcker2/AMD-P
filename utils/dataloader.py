import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from pathlib import Path
from .logger import logger

class CustomDataLoader:
    """Generate data loader from raw data."""

    def __init__(
            self, data, batch_size, seq_len, pred_len, feature_type, target='OT'
    ):
        self.data = Path(data)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.feature_type = feature_type
        self.target = target
        self.target_slice = slice(0, None)

        self._read_data()

    @staticmethod
    def _read_csv_with_encoding(filepath):
        """
        尝试多种编码读取CSV文件
        """
        encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030']
        for encoding in encodings:
            try:
                df = pd.read_csv(filepath, encoding=encoding)
                return df, encoding
            except UnicodeDecodeError:
                continue
            except Exception as e:
                continue
        raise ValueError(f"无法使用任何已知编码读取文件: {filepath}")

    def _read_data(self):
        """Load raw data and split datasets."""
        df_raw = None
        if self.data.stem.startswith('PEMS'):
            data_raw = np.load(self.data)
            data_raw = data_raw['data'][:,:,0]
            df_raw = pd.DataFrame(data_raw)
        else:
            df_raw, used_encoding = self._read_csv_with_encoding(self.data)

        # S: univariate-univariate, M: multivariate-multivariate, MS: 
        # multivariate-univariate
        if self.data.stem.startswith('solar'):
            df = df_raw
        elif self.data.stem.startswith('PEMS'):
            df = df_raw
        elif self.data.stem.startswith('carbon'):
            # 处理碳交易数据
            df = df_raw.set_index('date')
            # 确保日期索引正确
            df.index = pd.to_datetime(df.index)
            # 按日期排序
            df = df.sort_index()
        else:
            df = df_raw.set_index('date')
        
        if self.feature_type == 'S':
            df = df[[self.target]]
        elif self.feature_type == 'MS':
            target_idx = df.columns.get_loc(self.target)
            self.target_slice = slice(target_idx, target_idx + 1)

        # split train/valid/test
        n = len(df)
        if self.data.stem.startswith('ETTm'):
            train_end = 12 * 30 * 24 * 4
            val_end = train_end + 4 * 30 * 24 * 4
            test_end = val_end + 4 * 30 * 24 * 4
        elif self.data.stem.startswith('ETTh'):
            train_end = 12 * 30 * 24
            val_end = train_end + 4 * 30 * 24
            test_end = val_end + 4 * 30 * 24
        elif self.data.stem.startswith('PEMS'):
            train_end = int(n * 0.6)
            val_end = n - int(n * 0.2)
            test_end = n
        elif self.data.stem.startswith('carbon'):
            # 碳交易数据的分割
            train_end = int(n * 0.7)
            val_end = n - int(n * 0.15)
            test_end = n
        else:
            train_end = int(n * 0.7)
            val_end = n - int(n * 0.2)
            test_end = n
        
        train_df = df[:train_end]
        val_df = df[train_end - self.seq_len: val_end]
        test_df = df[val_end - self.seq_len: test_end]

        READ_SHAPE = 1
        if READ_SHAPE:
            print("train : ", len(train_df) - self.seq_len + 1)
            print("valid : ", len(val_df) - self.seq_len + 1)
            print("test  : ", len(test_df) - self.seq_len + 1)

        # standardize by training set
        self.scaler = StandardScaler()
        self.scaler.fit(train_df.values)

        def scale_df(df, scaler):
            data = scaler.transform(df.values)
            return pd.DataFrame(data, index=df.index, columns=df.columns)

        self.train_df = scale_df(train_df, self.scaler)
        self.val_df = scale_df(val_df, self.scaler)
        self.test_df = scale_df(test_df, self.scaler)
        self.n_feature = self.train_df.shape[-1]

    def _make_dataset(self, data, shuffle=True, drop_last=True):
        data = np.array(data, dtype=np.float32)

        # 检查数据中是否有NaN值
        if np.isnan(data).any():
            logger.debug("数据中包含 NaN 值！")
            # 用0填充NaN值
            data = np.nan_to_num(data, nan=0.0)

        data_x = torch.tensor(data, dtype=torch.float32)
        data_y = torch.tensor(data[:, self.target_slice], dtype=torch.float32)

        return DataLoader(
            CustomDataset(data_x, data_y, self.seq_len, self.pred_len),
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last
        )

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def get_train(self, shuffle=True):
        return self._make_dataset(self.train_df, shuffle=shuffle)

    def get_val(self, shuffle=True):
        return self._make_dataset(self.val_df, shuffle=shuffle)

    def get_test(self):
        return self._make_dataset(self.test_df, shuffle=False, drop_last=False)


class CustomDataset(Dataset):
    def __init__(self, data_x, data_y, seq_len, pred_len):
        self.data_x = data_x
        self.data_y = data_y

        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        # 确保返回正确的长度，避免索引越界
        return self.data_x.shape[0] - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        # 确保索引不会超出范围
        if idx + self.seq_len + self.pred_len > self.data_x.shape[0]:
            # 调整索引，确保不会越界
            idx = self.data_x.shape[0] - self.seq_len - self.pred_len
        
        x = self.data_x[idx: idx + self.seq_len]
        y = self.data_y[idx + self.seq_len: idx + self.seq_len + self.pred_len]
        
        # 检查是否有NaN值
        if torch.isnan(x).any() or torch.isnan(y).any():
            logger.debug(f"CustomDataset 中存在 NaN 值！idx={idx}")
            logger.debug(f"x shape: {x.shape}, y shape: {y.shape}")
            # 用0填充NaN值
            x = torch.nan_to_num(x, nan=0.0)
            y = torch.nan_to_num(y, nan=0.0)
        
        return x, y