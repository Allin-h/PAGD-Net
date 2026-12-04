import os
import pickle

import numpy as np
import scipy.io as sio
import torch
from scipy.stats import zscore
from torch.utils.data import Dataset

# Data root can be overridden via the EEG_DATA_ROOT environment variable
# (e.g. set to "D:/EegDatasets" for local runs). Defaults to the server path.
ROOT = os.environ.get("EEG_DATA_ROOT", "/home/hzh/EegDatasets")


class EmotionDataset(Dataset):
    def __init__(self, subject_id, session, dataset_name="seed"):
        self.dataset_names = ["seed", "seed_iv", "seed_v"]

        if self.dataset_names[0] == dataset_name:
            self.eeg_file_name = f"{ROOT}/SEED/eeg_used_4s/{subject_id}_{session}.npz"
            # self.eeg_file_name = f"D:/EegDatasets/SEED/eeg_used_4s/{subject_id}_{session}.npz"

            eeg_data_npz = np.load(self.eeg_file_name)
            # print(eeg_data_npz.files)
            train_eeg_datas = []
            eeg_datas_train = pickle.loads(eeg_data_npz["train_data"])
            for key in list(eeg_datas_train.keys()):
                train_eeg_datas.append(eeg_datas_train[key][:, :, np.newaxis])
            train_eeg_datas = np.concatenate(train_eeg_datas, axis=2)

            eeg_datas_test = pickle.loads(eeg_data_npz["test_data"])
            test_eeg_datas = []
            for key in list(eeg_datas_test.keys()):
                test_eeg_datas.append(eeg_datas_test[key][:, :, np.newaxis])
            test_eeg_datas = np.concatenate(test_eeg_datas, axis=2)

            self.eeg_datas = zscore(np.concatenate((train_eeg_datas, test_eeg_datas), axis=0))
            # self.eeg_datas = np.concatenate((train_eeg_datas, test_eeg_datas), axis=0)

            eeg_labels_train = eeg_data_npz["train_label"]
            eeg_labels_test = eeg_data_npz["test_label"]
            self.labels = np.concatenate((eeg_labels_train, eeg_labels_test), axis=0)

            self.eye_file_name = f"{ROOT}/SEED/eye_tracking_feature/{subject_id}_{session}"
            # self.eye_file_name = f"D:/EegDatasets/SEED/eye_tracking_feature/{subject_id}_{session}"
            eye_data_dict = pickle.load(open(self.eye_file_name, "rb"))
            eye_train_datas = eye_data_dict["train_data_eye"]
            eye_test_datas = eye_data_dict["test_data_eye"]
            self.eye_datas = zscore(np.concatenate((eye_train_datas, eye_test_datas), axis=0))
            # self.eye_datas = np.concatenate((eye_train_datas, eye_test_datas), axis=0)
            # print(self.eeg_datas.shape, self.eye_datas.shape, self.labels.shape)

        elif dataset_name == self.dataset_names[1]:
            self.eeg_file_name = f"{ROOT}/SEED_IV/eeg_feature_smooth/{session}/{subject_id}.mat"
            # self.eeg_file_name = f"D:/EegDatasets/SEED_IV/eeg_feature_smooth/{session}/{subject_id}.mat"
            self.dataset_label = [[1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
                                  [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
                                  [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0]]

            eeg_data_dict = sio.loadmat(self.eeg_file_name)

            eeg_datas = []
            labels = []
            for i in range(1, 25):
                data = eeg_data_dict[f"de_LDS{i}"]
                data = data.transpose(1, 0, 2)
                eeg_datas.append(data)
                labels.append(np.ones(data.shape[0], dtype=np.int64) * (self.dataset_label[session - 1][i-1]))

            self.eeg_datas = zscore(np.concatenate(eeg_datas, axis=0))
            # self.eeg_datas = np.concatenate(eeg_datas, axis=0)
            self.labels = np.concatenate(labels, axis=0)

            self.eye_file_name = f"{ROOT}/SEED_IV/eye_feature_smooth/{session}/{subject_id}.mat"
            # self.eye_file_name = f"D:/EegDatasets/SEED_IV/eye_feature_smooth/{session}/{subject_id}.mat"
            eye_data_dict = sio.loadmat(self.eye_file_name)

            eye_datas = []
            for i in range(1, 25):
                data = eye_data_dict[f"eye_{i}"]
                data = data.transpose(1, 0)

                # 查找数据中的nan值，并进行插值，第15被试第3会话第6试次存在nan值
                nan_mask = np.isnan(data)
                if nan_mask.any():
                    # 使用均值填充
                    mean = np.nanmean(data)
                    data = np.where(nan_mask, mean, data)

                eye_datas.append(data)

            self.eye_datas = zscore(np.concatenate(eye_datas, axis=0))
            # self.eye_datas = np.concatenate(eye_datas, axis=0)
            # print(self.eeg_datas.shape, self.eye_datas.shape)

        else:
            self.eeg_file_name = f"{ROOT}/SEED_V/EEG_DE_features/{subject_id}_123.npz"
            # self.eeg_file_name = f"D:/EegDatasets/SEED_V/EEG_DE_features/{subject_id}_123.npz"

            eeg_data_npz = np.load(self.eeg_file_name)
            eeg_datas_dict =pickle.loads(eeg_data_npz["data"])
            eeg_labels_dict =pickle.loads(eeg_data_npz["label"])

            eeg_datas = []
            labels = []
            for i in range((session-1) * 15, session * 15):
                data = eeg_datas_dict[i].reshape(-1, 62, 5)
                eeg_datas.append(data)

                label = eeg_labels_dict[i]
                labels.append(label)

            self.eeg_datas = zscore(np.concatenate(eeg_datas, axis=0))
            # self.eeg_datas = np.concatenate(eeg_datas, axis=0)
            self.labels = np.concatenate(labels, axis=0)
            # print(self.eeg_datas.shape, self.labels.shape)

            self.eye_file_name = f"{ROOT}/SEED_V/Eye_movement_features/{subject_id}_123.npz"
            # self.eye_file_name = f"D:/EegDatasets/SEED_V/Eye_movement_features/{subject_id}_123.npz"
            eye_data_npz = np.load(self.eye_file_name)
            eye_datas_dict =pickle.loads(eye_data_npz["data"])

            eye_datas = []
            for i in range((session-1) * 15, session * 15):
                data = eye_datas_dict[i]
                eye_datas.append(data)

            self.eye_datas = zscore(np.concatenate(eye_datas, axis=0))

        np.random.seed(42)
        idx = np.random.permutation(len(self.eeg_datas))
        self.eeg_datas = self.eeg_datas[idx]
        self.eye_datas = self.eye_datas[idx]
        self.labels = self.labels[idx]

    def __len__(self):
        return len(self.eeg_datas)

    def __getitem__(self, index):
        # ``asarray`` casts on the first call and is a no-op afterwards;
        # ``astype`` copied the WHOLE dataset on every single access.
        self.eeg_datas = np.asarray(self.eeg_datas, dtype=np.float32)
        self.eye_datas = np.asarray(self.eye_datas, dtype=np.float32)
        self.labels = np.asarray(self.labels, dtype=np.int64)
        return self.eeg_datas[index], self.eye_datas[index], self.labels[index]
