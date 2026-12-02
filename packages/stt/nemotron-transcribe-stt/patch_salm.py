from pathlib import Path

base = Path("/usr/local/lib/python3.14/dist-packages/nemo/collections/speechlm2/vllm")

p = base / "salm/__init__.py"
src = p.read_text()
old = 'AutoConfig.register("nemo_speechlm", NeMoSpeechLMConfig)'
new = 'AutoConfig.register("nemo_speechlm", NeMoSpeechLMConfig, exist_ok=True)'
if new not in src:
    assert old in src
    p.write_text(src.replace(old, new, 1))
print("patched: salm register exist_ok=True")

if "transformers_mtp_overrides" not in src:
    src = p.read_text()  # re-read: exist_ok patch was written above
    old_c = "def _nemo_speechlm_mtp_hf_config_override(hf_config):"
    new_c = "def _nemo_speechlm_mtp_hf_config_override(hf_config, transformers_mtp_overrides=None):"
    assert old_c in src
    src = src.replace(old_c, new_c, 1)
    # vLLM 0.34 passes MTP draft overrides; mirror the stock early-return branch
    marker = '    if hf_config.model_type == "nemo_speechlm":'
    ins = """    if transformers_mtp_overrides is not None:
        hf_config.update(transformers_mtp_overrides)
        return hf_config
"""
    assert marker in src
    src = src.replace(marker, ins + marker, 1)
    p.write_text(src)
print("patched: mtp hf_config_override signature (vLLM 0.34)")

# ── 4. port the encoder-cache binding to vLLM 0.34 ────────────────────────────
# 0.34 moved mm-encoding to EncoderRunner with no scheduler context; the legacy
# GPUModelRunner._execute_mm_encoder hook no longer exists, so the legacy bind
# silently no-ops (ImportError → return) and every capture reports no_capture.
# The shadowing def below handles the 0.34 layout: request→hash pairs come from
# the state-level execute_mm_encoder(scheduled_encoder_inputs), and the encode
# step is bracketed by _begin_step/_end_step exactly as the legacy hook did.
ctc = base / "salm/ctc_timestamps.py"
src_c = ctc.read_text()
if "_nemo_ctc_v34_bound" not in src_c:
    shim = '''

def install_encoder_cache_binding() -> None:  # noqa: F811 - deliberate 0.34 shadow
    """vLLM 0.34 layout: EncoderRunner + ModelState.execute_mm_encoder(scheduled)."""
    try:
        from vllm.v1.worker.gpu.model_states import interface as _states_iface
    except ImportError:  # pragma: no cover - older vLLM keeps the legacy bind
        return

    if getattr(_states_iface.ModelState.execute_mm_encoder, "_nemo_ctc_v34_bound", False):
        return

    import vllm.v1.worker.gpu.model_states.interface as _iface

    _original = _iface.ModelState.execute_mm_encoder

    def _execute_mm_encoder_v34(self, scheduled_encoder_inputs, *args, **kwargs):
        if active_aligner() is None or not _holds_captures():
            return _original(self, scheduled_encoder_inputs, *args, **kwargs)
        pairs = []
        try:
            feats_map = getattr(getattr(self.encoder_runner, "encoder_cache", None), "mm_features", None) or {}
            for req_id, positions in (scheduled_encoder_inputs or {}).items():
                per_req = feats_map.get(req_id) if hasattr(feats_map, "get") else None
                if per_req is None:
                    continue
                if hasattr(per_req, "get"):
                    lookup = per_req.get
                else:  # list indexed by input position
                    lookup = lambda i, _l=per_req: _l[i] if isinstance(i, int) and -len(_l) <= i < len(_l) else None
                for pos in positions or []:
                    identifier = getattr(lookup(pos), "identifier", None)
                    if identifier:
                        pairs.append((req_id, identifier))
        except Exception:
            pairs = []
        if pairs:
            with _lock:
                _request_items.update(Counter(req_id for req_id, _ in pairs))
            _record_request_hashes(pairs)
        try:
            mm_hashes, _kw = self.encoder_runner.prepare_mm_inputs(scheduled_encoder_inputs)
        except Exception:
            mm_hashes = []
        _begin_step(mm_hashes)
        try:
            return _original(self, scheduled_encoder_inputs, *args, **kwargs)
        finally:
            _end_step()

    _execute_mm_encoder_v34._nemo_ctc_v34_bound = True
    _iface.ModelState.execute_mm_encoder = _execute_mm_encoder_v34
    logging.info("[NeMoSpeechLM] CTC timestamp inputs bound to vLLM 0.34 EncoderRunner path.")
'''
    ctd = src_c + shim
    ctc.write_text(ctd)
print("patched: encoder-cache binding ported to vLLM 0.34")

q = base / "salm/runtime_compat.py"
src = q.read_text()
old_a = """    original = getattr(chat_utils, "_parse_chat_message_content_parts", None)
    if not callable(original):
        raise TypeError"""
new_a = """    original = getattr(chat_utils, "_parse_chat_message_content_parts", None)
    if not callable(original):
        original = getattr(chat_utils, "parse_chat_message_content_parts", None)
    if not callable(original):
        raise TypeError"""
old_b = """    _parse_chat_message_content_parts._nemo_speechlm_exact_training_prompt = True
    chat_utils._parse_chat_message_content_parts = _parse_chat_message_content_parts"""
new_b = """    _parse_chat_message_content_parts._nemo_speechlm_exact_training_prompt = True
    chat_utils._parse_chat_message_content_parts = _parse_chat_message_content_parts
    chat_utils.parse_chat_message_content_parts = _parse_chat_message_content_parts
    try:
        from vllm.renderers.chat_utils import chat_message as _chat_message_mod

        _chat_message_mod.parse_chat_message_content_parts = (
            _parse_chat_message_content_parts
        )
    except (ImportError, AttributeError):
        pass"""
if "chat_message_mod" not in src:
    assert old_a in src
    assert old_b in src
    q.write_text(src.replace(old_a, new_a, 1).replace(old_b, new_b, 1))
print("patched: runtime_compat vLLM 0.34 chat API")
