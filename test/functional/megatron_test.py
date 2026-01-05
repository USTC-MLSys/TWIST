from dcllm.megatron import initialize_dcllm_megatron

def _add_user_args(parser):
    group = parser.add_argument_group(title='user defined extra args')
    group.add_argument('--test', action='store_true', help='testtest')
    return parser

args = initialize_dcllm_megatron('/data/haiqwa/gpt/gpt/code/Megatron-LM-Core-v0.5.0', _add_user_args)