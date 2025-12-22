"""
PHI (Protected Health Information) detection using Stanford Deidentifier.

Provides modular functions for detecting and classifying PHI entities in text
using the StanfordAIMI/stanford-deidentifier-base model.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


# Default model identifier
DEFAULT_MODEL = "StanfordAIMI/stanford-deidentifier-base"

# PHI entity types recognized by the Stanford model
PHI_ENTITY_TYPES = [
    "DATE",
    "TIME",
    "AGE",
    "PHONE",
    "EMAIL",
    "URL",
    "SSN",
    "IDNUM",
    "BIOID",
    "NAME",
    "LOCATION",
]


@dataclass
class PHIEntity:
    """A single detected PHI entity."""

    text: str
    entity_type: str
    start: int
    end: int
    confidence: float

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
        }


@dataclass
class PHIDetectionResult:
    """Result from PHI detection on text."""

    original_text: str
    entities: list[PHIEntity]
    redacted_text: str
    success: bool
    error: Optional[str] = None

    @property
    def has_phi(self) -> bool:
        """Check if any PHI was detected."""
        return len(self.entities) > 0

    @property
    def entity_count(self) -> int:
        """Get count of detected entities."""
        return len(self.entities)

    @property
    def entity_types_found(self) -> list[str]:
        """Get unique entity types found."""
        return list(set(e.entity_type for e in self.entities))

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "original_text": self.original_text,
            "entities": [e.to_dict() for e in self.entities],
            "redacted_text": self.redacted_text,
            "has_phi": self.has_phi,
            "entity_count": self.entity_count,
            "entity_types_found": self.entity_types_found,
            "success": self.success,
            "error": self.error,
        }


class PHIDetector:
    """
    PHI detector using Stanford Deidentifier model.

    Detects Protected Health Information in text and provides
    redaction capabilities with configurable allowlist/denylist.

    Parameters
    ----------
    model_name : str, default "StanfordAIMI/stanford-deidentifier-base"
        HuggingFace model identifier or local path.
    device : str | None, default None
        Device to run model on ("cpu", "cuda", "cuda:0", etc.).
        If None, auto-detects GPU availability.
    allowlist : set[str] | None, default None
        Set of terms to never classify as PHI (case-insensitive).
    denylist : set[str] | None, default None
        Set of terms to always classify as PHI (case-insensitive).
    min_confidence : float, default 0.5
        Minimum confidence threshold for entity detection.

    Examples
    --------
    >>> detector = PHIDetector()
    >>> result = detector.detect("Patient John Smith, DOB 01/15/1980")
    >>> print(result.redacted_text)
    Patient [NAME], DOB [DATE]
    >>> print(result.entities)
    [PHIEntity(text='John Smith', entity_type='NAME', ...), ...]
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        allowlist: Optional[set[str]] = None,
        denylist: Optional[set[str]] = None,
        min_confidence: float = 0.5,
    ):
        self.model_name = model_name
        self.min_confidence = min_confidence

        # Normalize allowlist/denylist to lowercase sets
        self.allowlist = {term.lower() for term in allowlist} if allowlist else set()
        self.denylist = {term.lower() for term in denylist} if denylist else set()

        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Lazy loading - model loaded on first use
        self._pipeline = None
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        """Load model and tokenizer if not already loaded."""
        if self._pipeline is not None:
            return

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_name)

        self._pipeline = pipeline(
            "ner",
            model=self._model,
            tokenizer=self._tokenizer,
            aggregation_strategy="simple",
            device=0 if self.device.startswith("cuda") else -1,
        )

    def _is_allowlisted(self, text: str) -> bool:
        """Check if text is in allowlist."""
        return text.lower() in self.allowlist

    def _is_denylisted(self, text: str) -> bool:
        """Check if text is in denylist."""
        return text.lower() in self.denylist

    def _normalize_entity_type(self, entity_group: str) -> str:
        """
        Normalize entity type from model output.

        The model outputs labels like "B-NAME", "I-DATE", etc.
        This extracts just the entity type.
        """
        # Remove B-, I-, L-, U- prefixes if present (BILOU tagging)
        if entity_group and len(entity_group) > 2 and entity_group[1] == "-":
            return entity_group[2:]
        return entity_group

    def detect(
        self,
        text: str,
        redaction_char: Optional[str] = None,
        redaction_format: str = "[{entity_type}]",
    ) -> PHIDetectionResult:
        """
        Detect PHI entities in text.

        Parameters
        ----------
        text : str
            Input text to analyze.
        redaction_char : str | None, default None
            If set, replace PHI with this character repeated.
            E.g., redaction_char="X" -> "John" becomes "XXXX".
        redaction_format : str, default "[{entity_type}]"
            Format string for redaction placeholders.
            Use {entity_type} for the entity type, {text} for original text.
            Only used if redaction_char is None.

        Returns
        -------
        PHIDetectionResult
            Detection result containing entities and redacted text.
        """
        if not text or not text.strip():
            return PHIDetectionResult(
                original_text=text,
                entities=[],
                redacted_text=text,
                success=True,
            )

        try:
            self._load_model()

            # Run NER pipeline
            raw_entities = self._pipeline(text)

            # Process and filter entities
            entities = []
            for entity in raw_entities:
                entity_text = entity["word"].strip()
                entity_type = self._normalize_entity_type(entity["entity_group"])
                confidence = entity["score"]

                # Skip if below confidence threshold
                if confidence < self.min_confidence:
                    continue

                # Skip if in allowlist
                if self._is_allowlisted(entity_text):
                    continue

                entities.append(PHIEntity(
                    text=entity_text,
                    entity_type=entity_type,
                    start=entity["start"],
                    end=entity["end"],
                    confidence=confidence,
                ))

            # Add denylisted terms that weren't detected
            entities = self._add_denylist_entities(text, entities)

            # Sort entities by start position (descending) for redaction
            entities_sorted = sorted(entities, key=lambda e: e.start, reverse=True)

            # Create redacted text
            redacted_text = text
            for entity in entities_sorted:
                if redaction_char:
                    replacement = redaction_char * len(entity.text)
                else:
                    replacement = redaction_format.format(
                        entity_type=entity.entity_type,
                        text=entity.text,
                    )
                redacted_text = (
                    redacted_text[:entity.start] +
                    replacement +
                    redacted_text[entity.end:]
                )

            # Re-sort entities by start position (ascending) for output
            entities = sorted(entities, key=lambda e: e.start)

            return PHIDetectionResult(
                original_text=text,
                entities=entities,
                redacted_text=redacted_text,
                success=True,
            )

        except Exception as e:
            return PHIDetectionResult(
                original_text=text,
                entities=[],
                redacted_text=text,
                success=False,
                error=str(e),
            )

    def _add_denylist_entities(
        self,
        text: str,
        existing_entities: list[PHIEntity],
    ) -> list[PHIEntity]:
        """
        Add denylist terms as entities if not already detected.

        Parameters
        ----------
        text : str
            Original text to search.
        existing_entities : list[PHIEntity]
            Already detected entities.

        Returns
        -------
        list[PHIEntity]
            Updated entity list including denylist matches.
        """
        if not self.denylist:
            return existing_entities

        # Get existing entity spans to avoid duplicates
        existing_spans = {(e.start, e.end) for e in existing_entities}

        text_lower = text.lower()
        new_entities = list(existing_entities)

        for term in self.denylist:
            # Find all occurrences of the term
            start = 0
            while True:
                pos = text_lower.find(term, start)
                if pos == -1:
                    break

                end = pos + len(term)

                # Check if this span overlaps with existing entities
                overlaps = any(
                    not (end <= es or pos >= ee)
                    for es, ee in existing_spans
                )

                if not overlaps:
                    # Extract actual text (preserving case)
                    actual_text = text[pos:end]
                    new_entities.append(PHIEntity(
                        text=actual_text,
                        entity_type="DENYLIST",
                        start=pos,
                        end=end,
                        confidence=1.0,
                    ))
                    existing_spans.add((pos, end))

                start = end

        return new_entities

    def detect_batch(
        self,
        texts: list[str],
        redaction_char: Optional[str] = None,
        redaction_format: str = "[{entity_type}]",
        on_progress: Optional[callable] = None,
    ) -> list[PHIDetectionResult]:
        """
        Detect PHI in multiple texts.

        Parameters
        ----------
        texts : list[str]
            List of texts to analyze.
        redaction_char : str | None, default None
            Character for redaction (see detect method).
        redaction_format : str, default "[{entity_type}]"
            Format string for redaction placeholders.
        on_progress : callable | None, default None
            Optional callback function(current, total) for progress.

        Returns
        -------
        list[PHIDetectionResult]
            List of detection results, one per input text.
        """
        results = []
        total = len(texts)

        for i, text in enumerate(texts):
            if on_progress:
                on_progress(i + 1, total)

            result = self.detect(
                text=text,
                redaction_char=redaction_char,
                redaction_format=redaction_format,
            )
            results.append(result)

        return results

    def add_to_allowlist(self, terms: list[str] | set[str] | str) -> None:
        """
        Add terms to the allowlist.

        Parameters
        ----------
        terms : list[str] | set[str] | str
            Terms to add (case-insensitive).
        """
        if isinstance(terms, str):
            terms = [terms]
        self.allowlist.update(term.lower() for term in terms)

    def add_to_denylist(self, terms: list[str] | set[str] | str) -> None:
        """
        Add terms to the denylist.

        Parameters
        ----------
        terms : list[str] | set[str] | str
            Terms to add (case-insensitive).
        """
        if isinstance(terms, str):
            terms = [terms]
        self.denylist.update(term.lower() for term in terms)

    def remove_from_allowlist(self, terms: list[str] | set[str] | str) -> None:
        """Remove terms from the allowlist."""
        if isinstance(terms, str):
            terms = [terms]
        self.allowlist -= {term.lower() for term in terms}

    def remove_from_denylist(self, terms: list[str] | set[str] | str) -> None:
        """Remove terms from the denylist."""
        if isinstance(terms, str):
            terms = [terms]
        self.denylist -= {term.lower() for term in terms}

    def clear_allowlist(self) -> None:
        """Clear all allowlist entries."""
        self.allowlist.clear()

    def clear_denylist(self) -> None:
        """Clear all denylist entries."""
        self.denylist.clear()


# Module-level convenience functions

_default_detector: Optional[PHIDetector] = None


def get_detector(
    model_name: str = DEFAULT_MODEL,
    device: Optional[str] = None,
    allowlist: Optional[set[str]] = None,
    denylist: Optional[set[str]] = None,
    min_confidence: float = 0.5,
    force_new: bool = False,
) -> PHIDetector:
    """
    Get or create a PHI detector instance.

    Uses a cached default detector if parameters match defaults,
    otherwise creates a new instance.

    Parameters
    ----------
    model_name : str, default "StanfordAIMI/stanford-deidentifier-base"
        HuggingFace model identifier.
    device : str | None, default None
        Device to run on.
    allowlist : set[str] | None, default None
        Terms to never classify as PHI.
    denylist : set[str] | None, default None
        Terms to always classify as PHI.
    min_confidence : float, default 0.5
        Minimum confidence threshold.
    force_new : bool, default False
        If True, always create a new instance.

    Returns
    -------
    PHIDetector
        Configured detector instance.
    """
    global _default_detector

    # Check if we can use the cached default detector
    use_default = (
        not force_new
        and model_name == DEFAULT_MODEL
        and allowlist is None
        and denylist is None
        and min_confidence == 0.5
    )

    if use_default:
        if _default_detector is None:
            _default_detector = PHIDetector(
                model_name=model_name,
                device=device,
                min_confidence=min_confidence,
            )
        return _default_detector

    return PHIDetector(
        model_name=model_name,
        device=device,
        allowlist=allowlist,
        denylist=denylist,
        min_confidence=min_confidence,
    )


def detect_phi(
    text: str,
    allowlist: Optional[set[str]] = None,
    denylist: Optional[set[str]] = None,
    min_confidence: float = 0.5,
    redaction_char: Optional[str] = None,
    redaction_format: str = "[{entity_type}]",
    device: Optional[str] = None,
) -> PHIDetectionResult:
    """
    Convenience function to detect PHI in text.

    Parameters
    ----------
    text : str
        Input text to analyze.
    allowlist : set[str] | None, default None
        Terms to never classify as PHI.
    denylist : set[str] | None, default None
        Terms to always classify as PHI.
    min_confidence : float, default 0.5
        Minimum confidence threshold.
    redaction_char : str | None, default None
        Character to use for redaction.
    redaction_format : str, default "[{entity_type}]"
        Format string for redaction placeholders.
    device : str | None, default None
        Device to run on.

    Returns
    -------
    PHIDetectionResult
        Detection result with entities and redacted text.

    Examples
    --------
    >>> result = detect_phi("Patient John Smith, DOB 01/15/1980")
    >>> print(result.redacted_text)
    Patient [NAME], DOB [DATE]
    """
    detector = get_detector(
        device=device,
        allowlist=allowlist,
        denylist=denylist,
        min_confidence=min_confidence,
        force_new=bool(allowlist or denylist or min_confidence != 0.5),
    )

    return detector.detect(
        text=text,
        redaction_char=redaction_char,
        redaction_format=redaction_format,
    )


def detect_phi_batch(
    texts: list[str],
    allowlist: Optional[set[str]] = None,
    denylist: Optional[set[str]] = None,
    min_confidence: float = 0.5,
    redaction_char: Optional[str] = None,
    redaction_format: str = "[{entity_type}]",
    device: Optional[str] = None,
    on_progress: Optional[callable] = None,
) -> list[PHIDetectionResult]:
    """
    Convenience function to detect PHI in multiple texts.

    Parameters
    ----------
    texts : list[str]
        List of texts to analyze.
    allowlist : set[str] | None, default None
        Terms to never classify as PHI.
    denylist : set[str] | None, default None
        Terms to always classify as PHI.
    min_confidence : float, default 0.5
        Minimum confidence threshold.
    redaction_char : str | None, default None
        Character to use for redaction.
    redaction_format : str, default "[{entity_type}]"
        Format string for redaction placeholders.
    device : str | None, default None
        Device to run on.
    on_progress : callable | None, default None
        Optional callback function(current, total) for progress.

    Returns
    -------
    list[PHIDetectionResult]
        List of detection results.
    """
    detector = get_detector(
        device=device,
        allowlist=allowlist,
        denylist=denylist,
        min_confidence=min_confidence,
        force_new=bool(allowlist or denylist or min_confidence != 0.5),
    )

    return detector.detect_batch(
        texts=texts,
        redaction_char=redaction_char,
        redaction_format=redaction_format,
        on_progress=on_progress,
    )


if __name__ == "__main__":
    import sys

    # Simple CLI for testing
    if len(sys.argv) < 2:
        print("Usage: python phi_detector.py <text>")
        print("       python phi_detector.py --file <file_path>")
        sys.exit(1)

    if sys.argv[1] == "--file" and len(sys.argv) > 2:
        with open(sys.argv[2], "r") as f:
            text = f.read()
    else:
        text = " ".join(sys.argv[1:])

    print(f"Input: {text}")
    print("-" * 50)

    result = detect_phi(text)

    if result.success:
        print(f"Redacted: {result.redacted_text}")
        print(f"\nEntities found: {result.entity_count}")
        for entity in result.entities:
            print(f"  - '{entity.text}' ({entity.entity_type}) "
                  f"[{entity.start}:{entity.end}] conf={entity.confidence:.2f}")
    else:
        print(f"Error: {result.error}")
