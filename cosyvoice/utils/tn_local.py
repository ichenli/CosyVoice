# Copyright (c) 2026
# Local text-normalization fallback for macOS.
#
# `from wetext import Normalizer` pulls in modelscope -> transformers -> scipy at
# import time. On this machine the scipy binary wheels cannot be dlopen'ed
# ("section '__DATA/__thread_bss' has a zero-fill section type"), so the whole
# wetext frontend silently degrades to "no frontend is avaliable" and numbers /
# percentages / dates are fed to the tokenizer as raw digits.
#
# kaldifst itself works fine and the FST bundle is already cached locally, so we
# load the same FSTs directly and skip modelscope entirely.
import importlib.util
import os
import re
import string

from kaldifst import TextNormalizer as _fst_normalizer

_CACHE_CANDIDATES = (
    os.path.expanduser('~/.cache/modelscope/hub/pengzhendong/wetext'),
    os.path.expanduser('~/.cache/modelscope/hub/damo/wetext'),
)


def _find_resource_dir():
    env = os.environ.get('WETEXT_RESOURCE_DIR')
    if env and os.path.isdir(env):
        return env
    for path in _CACHE_CANDIDATES:
        if os.path.isdir(os.path.join(path, 'zh', 'tn')):
            return path
    raise FileNotFoundError(
        'wetext FST resource not found. Set WETEXT_RESOURCE_DIR to the '
        'pengzhendong/wetext snapshot directory.')


def _load_token_parser():
    """Import wetext/token_parser.py by file path without running wetext/__init__."""
    try:
        spec = importlib.util.find_spec('wetext')
        pkg_dir = list(spec.submodule_search_locations)[0]
    except Exception:
        pkg_dir = None
    if pkg_dir:
        file_path = os.path.join(pkg_dir, 'token_parser.py')
        if os.path.isfile(file_path):
            mod_spec = importlib.util.spec_from_file_location('_wetext_token_parser', file_path)
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
            return module.TokenParser
    # minimal fallback: keep the raw tagged string order
    class _IdentityParser:
        def __init__(self, lang, operator):
            pass

        def reorder(self, text):
            return text
    return _IdentityParser


_TOKEN_PARSER = _load_token_parser()


class Normalizer:
    """API-compatible subset of wetext.Normalizer (lang='auto' | 'zh' | 'en')."""

    def __init__(self, tagger_path=None, verbalizer_path=None, lang='auto',
                 operator='tn', remove_erhua=False, enable_0_to_9=False,
                 resource_dir=None):
        assert lang in ('auto', 'en', 'zh')
        assert operator in ('tn', 'itn')
        self.lang = lang
        self.operator = operator
        self.taggers = {}
        self.verbalizers = {}
        if tagger_path is not None and verbalizer_path is not None:
            self.taggers[lang] = _fst_normalizer(tagger_path)
            self.verbalizers[lang] = _fst_normalizer(verbalizer_path)
            return
        base = resource_dir or _find_resource_dir()
        tagger_name = 'tagger_enable_0_to_9.fst' if (operator == 'itn' and enable_0_to_9) else 'tagger.fst'
        for item in ('en', 'zh'):
            if lang not in ('auto', item):
                continue
            root = os.path.join(base, item, operator)
            # remove_erhua only ships a zh verbalizer
            verbalizer = 'verbalizer_remove_erhua.fst' if (operator == 'tn' and remove_erhua and item == 'zh') \
                else 'verbalizer.fst'
            self.taggers[item] = _fst_normalizer(os.path.join(root, tagger_name))
            self.verbalizers[item] = _fst_normalizer(os.path.join(root, verbalizer))

    def tag(self, text, lang=None):
        return self.taggers[lang or self.lang](text)

    def verbalize(self, text, lang=None):
        lang = lang or self.lang
        text = _TOKEN_PARSER(lang, self.operator).reorder(text)
        return self.verbalizers[lang](text)

    @staticmethod
    def contains_chinese(string):
        return any('\u4e00' <= ch <= '\u9fff' for ch in string)

    def normalize(self, text):
        if self.operator == 'itn' or bool(re.search(r'\d', text)):
            lang = self.lang
            if lang == 'auto':
                lang = 'zh' if self.contains_chinese(text) else 'en'
            return self.verbalize(self.tag(text, lang), lang)
        return text
