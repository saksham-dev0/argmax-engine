"""Converts chat messages to tokens, and tokens back to text."""

from pathlib import Path

from tokenizers import Tokenizer

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class ChatTokenizer:
    """Applies Qwen's chat format: <|im_start|>role, text, <|im_end|>."""

    def __init__(self, directory):
        self.tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        # Message text is never parsed for control tokens. Otherwise a user
        # could type <|im_end|> and forge a system message.
        self.tokenizer.encode_special_tokens = True
        self._start = self.tokenizer.token_to_id("<|im_start|>")
        self._end = self.tokenizer.token_to_id("<|im_end|>")
        self.stop_ids = {self._end, self.tokenizer.token_to_id("<|endoftext|>")}

    def encode_chat(self, messages):
        """Token ids for the conversation, ending where the reply should begin."""
        if messages[0]["role"] != "system":
            messages = [{"role": "system", "content": DEFAULT_SYSTEM}, *messages]
        ids = []
        for m in messages:
            ids += [self._start, *self._text(f"{m['role']}\n{m['content']}"), self._end, *self._text("\n")]
        return [*ids, self._start, *self._text("assistant\n")]

    def _text(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids


class TextStream:
    """Decodes tokens one at a time, holding back incomplete characters.

    One emoji or Devanagari letter can span several tokens. Decoding those
    separately would print replacement marks instead of the character.
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._pending = []

    def push(self, token):
        self._pending.append(token)
        text = self._tokenizer.decode(self._pending)
        if text.endswith("\ufffd"):
            return ""
        self._pending = []
        return text

    def finish(self):
        """Whatever is left when generation ends partway through a character."""
        text, self._pending = self._tokenizer.decode(self._pending), []
        return text
