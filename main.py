from abc import ABC, abstractmethod

import pandas as pd
import ruptures as rpt

import matplotlib.pyplot as mplot

import unittest
import numpy as np

class csvReader(ABC):
    @abstractmethod
    def read(self, file_path):
        pass
        
class csvReaderPandas(csvReader):
    def read(self, file_path):
        return pd.read_csv(file_path)
    
class DataProcessor:
    def __init__(self, reader: csvReader):
        self.reader = reader
        
    def process(self, file_path):
        data = self.reader.read(file_path)
        return data

class ChangePointDetector:
    @abstractmethod
    def detect(self, signal):
        pass
    @abstractmethod
    def display(self):
        pass

class RupturesDetector(ChangePointDetector):
    def detect(self, signal, model="rbf"):
        algo = rpt.Pelt(model=model)
        return algo.fit(signal).predict(pen=10)
    
    def display(self, signal, result):
        mplot.figure(figsize=(10, 6))
        mplot.plot(signal, label="Signal")
        for cp in result:
            mplot.axvline(x=cp, color="red", linestyle="--", label="Change Point")
        mplot.legend()
        mplot.title("Change Point Detection")
        mplot.xlabel("Time")
        mplot.ylabel("Value")

class TestEmgDetect(unittest.TestCase):
    def setUp(self):
        # ダミー時系列データ作成
        self.test_csv = "test_data.csv"
        df = pd.DataFrame(np.random.normal(0, 1, 100))
        df.to_csv(self.test_csv, index=False, header=False)
        self.reader = csvReaderPandas()
        self.processor = DataProcessor(self.reader)
        self.detector = RupturesDetector()

    def test_csv_reader(self):
        data = self.reader.read(self.test_csv)
        data = data.dropna()
        self.assertGreater(data.shape[0], 0)

    def test_data_processor(self):
        data = self.processor.process(self.test_csv)
        data = data.dropna()
        self.assertGreater(data.shape[0], 0)

    def test_change_point_detector(self):
        data = self.processor.process(self.test_csv)
        signal = data.iloc[:, 0].values
        result = self.detector.detect(signal)
        self.assertIsInstance(result, list)
        
class EmgDetect:
    @staticmethod
    def main(csv_path):
        csv_path = csv_path
        data_processor = DataProcessor(csvReaderPandas())
        data = data_processor.process(csv_path)
        signal = data.iloc[:, 0].values

        # 変化点検出器のインスタンス化
        detector = RupturesDetector()
        result = detector.detect(signal)

        # 結果表示
        print("検出された変化点:", result)

        # 変化点を可視化（オプション）
        detector.display(signal, result)
        mplot.show()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        unittest.main(argv=[sys.argv[0]])
    else:
        EmgDetect.main("test_data.csv")