from __future__ import annotations

from model import TIGER


class SharedEmbeddingTIGER(TIGER):


    def __init__(self, config, tokenizer):
        shared_config = dict(config)
        shared_config['separate_encoder_decoder_embeddings'] = False
        shared_config['require_shared_sid_embeddings'] = True
        super().__init__(shared_config, tokenizer)
        self.config['separate_encoder_decoder_embeddings'] = False
        self.config['require_shared_sid_embeddings'] = True
        self._retie_and_assert_shared('initialization')

    def _retie_and_assert_shared(self, where):


        self.t5.encoder.embed_tokens = self.t5.shared
        self.t5.decoder.embed_tokens = self.t5.shared
        try:
            self.t5.encoder.set_input_embeddings(self.t5.shared)
            self.t5.decoder.set_input_embeddings(self.t5.shared)
        except Exception:
            pass
        self.t5.tie_weights()
        weights = {
            'encoder': self.t5.encoder.embed_tokens.weight,
            'decoder': self.t5.decoder.embed_tokens.weight,
            'shared': self.t5.shared.weight,
            'lm_head': self.t5.lm_head.weight,
        }
        pointers = {name: int(weight.data_ptr()) for name, weight in weights.items()}
        if len(set(pointers.values())) != 1:
            raise RuntimeError(
                'Shared SID embedding invariant failed at %s: %s' % (where, pointers)
            )
        return pointers

    def load_state_dict(self, state_dict, strict=True, assign=False):
        try:
            result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        except TypeError:
            result = super().load_state_dict(state_dict, strict=strict)
        self._retie_and_assert_shared('load_state_dict')
        return result

    def shared_embedding_status(self):
        pointers = self._retie_and_assert_shared('status')
        weight = self.t5.shared.weight
        return (
            '[SharedSID][STATUS] encoder=decoder=shared=lm_head True '
            'pointer=%d shape=%s trainable=%s'
            % (pointers['shared'], tuple(weight.shape), bool(weight.requires_grad))
        )
