"""Long-lived CUDA models. Each recognition turn gets fresh decoder state."""
from pathlib import Path
import os
import torch

ROOT = Path(os.environ.get("FRIDAY_HOME", Path.home()/".cache/friday-eou"))


class Parakeet:
    def __init__(self, block=2560, progress=None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; check NVIDIA driver and PyTorch")
        if not hasattr(torch.jit, "script"):
            from torch.jit._script import script
            torch.jit.script = script
        from nemo.collections.asr.models import EncDecRNNTBPEModel
        if progress:
            progress()
        self.block = block
        model = EncDecRNNTBPEModel.restore_from(str(ROOT/"model.nemo"), map_location="cpu")
        model.eval().cuda()
        model.preprocessor.featurizer.dither = 0
        model.preprocessor.featurizer.pad_to = 0
        cfg = model.cfg.decoding
        cfg.strategy = "greedy"
        cfg.preserve_alignments = False
        cfg.compute_timestamps = False
        model.change_decoding_strategy(cfg)
        if block == 1280:
            model.encoder.set_default_att_context_size([70, 0])
        self.model = model

    @torch.inference_mode()
    def decoder(self):
        model, block = self.model, self.block
        cache_size = model.encoder.streaming_cfg.pre_encode_cache_size[1]
        cache = model.encoder.get_initial_cache_state(batch_size=1)
        history = torch.zeros(1,128,cache_size,device="cuda")
        length = torch.tensor([block],device="cuda")
        pred = hyps = None

        @torch.inference_mode()
        def step(samples):
            nonlocal history, cache, pred, hyps
            signal = torch.from_numpy(samples).unsqueeze(0).cuda()
            features,n = model.preprocessor(input_signal=signal,length=length.clone())
            inputs = torch.cat((history,features[:,:,:block//160]),dim=2)
            history = inputs[:,:,-cache_size:].contiguous()
            with torch.autocast("cuda",dtype=torch.float16):
                pred,transcripts,c,t,l,hyps = model.conformer_stream_step(
                    processed_signal=inputs,processed_signal_length=n+cache_size,
                    cache_last_channel=cache[0],cache_last_time=cache[1],
                    cache_last_channel_len=cache[2],previous_hypotheses=hyps,
                    previous_pred_out=pred,keep_all_outputs=False,return_transcription=True)
            cache = (c,t,l)
            current = getattr(transcripts[0],"text",transcripts[0])
            torch.cuda.synchronize()
            return current
        torch.cuda.synchronize()
        return step


def phonon():
    import ptts
    folder = os.environ.get("FRIDAY_PHONON")
    if not folder:
        base = Path.home()/".cache/huggingface/hub/models--gradium--phonon-31m-en/snapshots"
        folder = next((p for p in base.glob("*") if (p/"config.json").exists()),None)
    if not folder:
        raise RuntimeError("Set FRIDAY_PHONON to the Phonon 31M checkpoint directory")
    voice = ptts.TTS(str(folder),device="cuda",lang="en")
    voice.synth("Ready.")
    return voice
