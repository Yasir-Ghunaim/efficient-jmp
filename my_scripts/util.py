def adjust_weights_for_reduced_mlp(state_dict, mlp_prefix, original_num_blocks, num_blocks_reduced):
    """
    Adjusts parameters from the original MLP to fit the reduced MLP configuration.

    Args:
        state_dict (dict): The state dictionary containing the model's parameters.
        mlp_prefix (str): The prefix for the MLP parameters in the state dictionary.
        original_num_blocks (int): The total number of blocks in the original model.
        num_blocks_reduced (int): The number of blocks in the reduced model.

    This function adjusts the MLP layer weights to fit the reduced number of blocks,
    ensuring compatibility with the reduced model architecture.
    """
    key_to_reduce = mlp_prefix + "out_mlp.0.linear.weight"
    teacher_weights = state_dict[key_to_reduce]
    
    out_dim_original, in_dim_original = teacher_weights.shape
    num_output_blocks = (in_dim_original // out_dim_original)

    assert num_output_blocks == (original_num_blocks + 1), \
        f"Expected the number of output blocks to be {original_num_blocks + 1}, found {num_output_blocks}"
    in_dim_reduced = out_dim_original * (num_blocks_reduced + 1)

    state_dict[key_to_reduce] = teacher_weights[:, :in_dim_reduced]

    print(f"Adjusted weights for {mlp_prefix} in state dict.")