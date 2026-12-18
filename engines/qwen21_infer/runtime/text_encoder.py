# Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional Qwen3-VL prompt encoding for text generation and RGBA edits."""

from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence


class Qwen3VLPromptEncoder:
    sys_prompt = "Comprehend and analyze the provided prompt."
    _system = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n"
    _assistant = "<|im_end|>\n<|im_start|>assistant\n"
    _image_slot = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    prompt_template_t2i = _system + "{}" + _assistant
    prompt_template_ti2i = _system + _image_slot + "{}" + _assistant

    def __init__(self, model_dir, *, device="cpu", dtype=torch.bfloat16, device_map=None, max_memory=None):
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        root = Path(model_dir)
        self.processor = Qwen3VLProcessor.from_pretrained(root / "processor")
        placement = {}
        if device_map is not None:
            placement["device_map"] = device_map
            if max_memory is not None:
                placement["max_memory"] = max_memory
        self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            root / "text_encoder", torch_dtype=dtype, **placement,
        ).eval()
        if device_map is None:
            self.text_encoder.to(device)
        system = [{"role": "system", "content": [{"type": "text", "text": self.sys_prompt}]}]
        tokens = self.processor.apply_chat_template(system, tokenize=True, return_dict=False)
        self._drop_idx = len(tokens) if isinstance(tokens[0], int) else len(tokens[0])
        self._img_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]

    @torch.inference_mode()
    def __call__(self, prompt, condition_images=None):
        prompts = [prompt] if isinstance(prompt, str) else prompt
        template = self.prompt_template_t2i
        kwargs = {}
        if condition_images:
            slots = " ".join(self._image_slot.replace("image1>", f"image{i}>")
                             for i in range(1, len(condition_images) + 1))
            template = self.prompt_template_ti2i.replace(self._image_slot, slots)
            images = []
            for image in condition_images:
                if not isinstance(image, Image.Image):
                    image = Image.fromarray(image)
                if image.mode == "RGBA":
                    white = Image.new("RGB", image.size, (255, 255, 255))
                    white.paste(image, mask=image.getchannel("A"))
                    image = white
                images.append(image)
            kwargs["images"] = images * len(prompts)

        inputs = self.processor(text=[template.format(p or " ") for p in prompts], padding=True,
                                padding_side="left", return_tensors="pt", **kwargs)
        try:
            input_device = self.text_encoder.get_input_embeddings().weight.device
        except (AttributeError, NotImplementedError):
            input_device = next(self.text_encoder.parameters()).device
        inputs = inputs.to(input_device)
        names = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")
        forward_kwargs = {name: getattr(inputs, name) for name in names if hasattr(inputs, name)}
        model = self.text_encoder.model
        text_model = getattr(model, "language_model", model)
        # Both transformers 4.x and 5.x must expose the residual before the final norm.
        handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            hidden = self.text_encoder(**forward_kwargs, output_hidden_states=True).hidden_states[-1]
        finally:
            handle.remove()

        keep = inputs.attention_mask.bool()
        embeds = [row[valid][self._drop_idx:] for row, valid in zip(hidden, keep.to(hidden.device))]
        slots = [ids[valid][self._drop_idx:] == self._img_token_id for ids, valid in zip(inputs.input_ids, keep)]
        masks = [row.new_ones(row.size(0), dtype=torch.long) for row in embeds]
        return tuple(pad_sequence(rows, batch_first=True) for rows in (embeds, masks, slots))
