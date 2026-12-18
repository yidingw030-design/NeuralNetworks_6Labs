from concurrent.futures import ThreadPoolExecutor
import random

import numpy as np
import torch


class EmotionSamples:
    def __init__(self, clips, setup, image_processor=None, audio_processor=None):
        self.clips = clips
        self.setup = setup
        self.image_processor = image_processor
        self.audio_processor = audio_processor
        self.task = setup["task"]
        if self.task == "audio":
            self.counts = np.ones(len(clips), dtype=int)
        else:
            stride = setup.get("anchor_stride", 1)
            self.counts = np.asarray([(len(c.frames) + stride - 1) // stride for c in clips])
        self.groups = np.repeat(np.arange(len(clips)), self.counts)
        self.offsets = np.concatenate([np.arange(count) for count in self.counts])
        self.clip_targets = np.stack([clip.target for clip in clips])

    def __len__(self):
        return len(self.groups)

    def sample(self, index, flip):
        group = self.groups[index]
        clip = self.clips[group]
        if self.task == "audio":
            return self.audio_processor(clip.audio), clip.target
        frame = self.offsets[index] * self.setup.get("anchor_stride", 1)
        size = self.setup["image_size"]
        if self.task == "frame":
            return self.image_processor(clip.frames[frame], clip.landmarks[frame], size, flip), clip.targets[frame]
        depth = self.setup["depth"]
        step = self.setup["temporal_step"]
        offsets = (np.arange(depth) - (depth - 1) // 2) * step
        indices = np.clip(frame + offsets, 0, len(clip.frames) - 1)
        images = [
            self.image_processor(clip.frames[i], clip.landmarks[i], size, flip) for i in indices
        ]
        return np.stack(images, axis=1), clip.target

    def batches(self, order, batch_size, workers, augment):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def queue(start):
                batch = order[start:start + batch_size]
                flips = [augment and random.random() < .5 for _ in batch]
                return [pool.submit(self.sample, index, flip) for index, flip in zip(batch, flips)]

            pending = queue(0)
            for start in range(0, len(order), batch_size):
                current = pending
                pending = queue(start + batch_size)
                samples, targets = zip(*(future.result() for future in current))
                if self.task == "audio":
                    lengths = np.array([features.shape[-1] for features in samples])
                    data = np.zeros((len(samples), 1, samples[0].shape[0], lengths.max()), dtype=np.float32)
                    for i, features in enumerate(samples):
                        data[i, 0, :, :lengths[i]] = features
                    extra = [torch.from_numpy(lengths)]
                else:
                    data = np.stack(samples)
                    extra = []
                yield torch.from_numpy(data), torch.from_numpy(np.stack(targets)), extra

    def by_clip(self, prediction):
        return np.stack([part.mean(0) for part in np.split(prediction, self.counts.cumsum()[:-1])])
