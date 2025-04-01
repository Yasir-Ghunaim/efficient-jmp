from jmp.models.equiformer_v2.so3 import SO3_Embedding
class InputsAndActivations:
    """ Class for extracting inputs and activations from targetted intermediate layers """

    def __init__(self, model, target_layers, reshape_transform):
        self.model = model
        self.gradients = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.handles = []
        self.inputs = []
        for target_layer in target_layers:
            self.handles.append(
                target_layer.register_forward_hook(self.save_activation))


    def save_activation(self, module, input, output):
        activation = output
        # self.inputs.append(input[0])

        # Check if activation is an instance of SO3_Embedding
        if isinstance(activation, SO3_Embedding):
            activation = activation.embedding  # Extract the actual tensor representation


        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)

        if isinstance(activation, tuple):
            activation[0].retain_grad()
            activation[1].retain_grad()
        else:
            activation.retain_grad()
        self.activations.append(activation)


    def __call__(self, x):
        self.activations = []
        self.inputs = []
        return self.model(x)

    def release(self):
        for handle in self.handles:
            handle.remove()