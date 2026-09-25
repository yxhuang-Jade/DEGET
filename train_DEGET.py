import model as base_model
from shared_embedding_model import SharedEmbeddingTIGER
base_model.TIGER = SharedEmbeddingTIGER
import train
train.TIGER = SharedEmbeddingTIGER

if __name__ == '__main__':
    train.main()
