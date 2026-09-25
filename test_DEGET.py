import model as base_model
from shared_embedding_model import SharedEmbeddingTIGER
base_model.TIGER = SharedEmbeddingTIGER
import test

test.TIGER = SharedEmbeddingTIGER

if __name__ == '__main__':
    test.main()
