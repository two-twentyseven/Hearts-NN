"""Legal-move helpers shared by engines and encoders."""

from __future__ import annotations

import torch
from torch import Tensor

from hearts.state import DECK_SIZE


def legal_mask_from_cards(legal_cards: list) -> Tensor:
    """Build a length-52 bool mask from a list of ``Card`` objects."""
    mask = torch.zeros(DECK_SIZE, dtype=torch.bool)
    for card in legal_cards:
        mask[card.card_id] = True
    return mask
