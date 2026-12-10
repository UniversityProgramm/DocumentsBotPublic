"""Выделение сущностей запроса моделью GLiNER, без зависимости от Telegram."""


class GLiNEREntityExtractor:
    """Адаптер к GLiNER: возвращает фразы из исходного запроса."""

    LABELS = ('document type', 'standard number')

    def __init__(self, model, threshold: float = 0.35):
        if not 0 <= threshold <= 1:
            raise ValueError('GLiNER threshold must be between 0 and 1')
        self.model = model
        self.threshold = threshold

    @classmethod
    def from_pretrained(cls, model_name: str, threshold: float = 0.35):
        # GLiNER and its large dependencies are only needed when enabled.
        from gliner import GLiNER
        return cls(GLiNER.from_pretrained(model_name, local_files_only=True), threshold=threshold)

    def extract(self, query: str) -> list[str]:
        entities = self.model.predict_entities(query, list(self.LABELS), threshold=self.threshold)
        return [entity['text'] for entity in entities if isinstance(entity.get('text'), str)]
