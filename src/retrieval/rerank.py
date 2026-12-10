class CrossEncoderReranker:
    """Scores (query, document) pairs jointly. Slower than embeddings, so it is only used on a short candidate list."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: list) -> list:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]
