from src.core.dataset_ingestor import DatasetIngestor
import inspect

ingestor = DatasetIngestor()
print(f"File: {inspect.getfile(DatasetIngestor)}")
print(f"Signature: {inspect.signature(ingestor.load_cert_dataset)}")

try:
    ingestor.load_cert_dataset(user_limit=10, logon_file=None, device_file=None)
    print("Success: Method matches!")
except TypeError as e:
    print(f"Fail: {e}")
