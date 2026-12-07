class DotDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except Exception as e:
            raise AttributeError


def set_gpu_memory_grow():
    import tensorflow as tf    
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
