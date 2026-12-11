/**
 * 极简 i18n：键就是英文原文，值是该原文的简体中文。
 *
 * 语言选择顺序：URL ?lang=zh|en → localStorage('lumina-locale') → 系统语言 navigator.language
 * （中文系统自动用中文，其他语言保持英文）。
 *
 * 用法：
 *   import { t } from '$lib/i18n';
 *   <p>{t('New chat')}</p>
 *   {@const label = t('Settings')}
 *
 * 未收录的字符串原样返回英文 —— 所以漏翻不会白屏，只会露出英文。
 */
import { ZH_UI } from './zh-ui';

export type Locale = 'en' | 'zh';

export const ZH: Record<string, string> = {
	// ---------- 侧边栏 / 导航 / 通用按钮 ----------
	'New chat': '新对话',
	'New Chat': '新对话',
	'Search': '搜索',
	'Settings': '设置',
	'Recent conversations': '最近对话',
	'Open Sidebar': '展开侧边栏',
	'Open sidebar': '展开侧边栏',
	'Go to start': '回到主页',
	'Expand navigation': '展开导航',
	'Close': '关闭',
	'Close tab': '关闭标签页',
	'Close sidebar': '收起侧边栏',
	'No results found': '没有匹配结果',
	'No conversations yet': '还没有对话',
	'Conversations': '对话',
	'Models': '模型',
	'More': '更多',
	'Delete': '删除',
	'Rename': '重命名',
	'Cancel': '取消',
	'Save': '保存',
	'Confirm': '确定',
	'Copy': '复制',
	'Copied': '已复制',
	'Retry': '重试',
	'Stop': '停止',
	'Send': '发送',
	'Attach': '附件',
	'Continue': '继续',
	'Edit': '编辑',
	'Done': '完成',
	'About': '关于',
	'Version': '版本',
	'Loading...': '加载中…',
	'Loading': '加载中',

	// ---------- 聊天区 ----------
	'Hello there': '你好',

	// ---------- 上下文压缩（Build 40） ----------
	'Compressing context...': '正在压缩上下文…',
	'Done, compressed {n} tokens': '完成，压缩了 {n} Token',
	'This conversation has been compacted {m} times': '本对话已压缩 {m} 次。',
	'Context compaction failed': '上下文压缩失败',

	// ---------- 技能（Build 41） ----------
	'Skills': '技能',
	'{n} skills': '{n} 个技能',
	'Type a message...': '输入消息…',
	'Type a message': '输入消息',
	'Type a message or upload files to get started': '输入消息，或上传文件开始对话',
	'Upload files': '上传文件',
	'Attach files': '添加附件',
	'Upload image': '上传图片',
	'Reasoning': '思考',
	'Thinking': '思考中',
	'Tool call': '工具调用',
	'Response': '回复',
	'New conversation': '新对话',
	'Chat': '对话',
	'Search conversations...': '搜索对话…',
	'Close Sidebar': '收起侧边栏',
	'Collapse navigation': '收起导航',


	// ---------- 设置：分区 ----------
	'General': '通用',
	'Display': '显示',
	'Tools': '工具',
	'Agentic': '智能体',
	'Import/Export': '导入 / 导出',
	'Sampling & Penalties': '采样与惩罚',
	'Developer': '开发者',

	// ---------- 设置：项目标题 ----------
	'Theme': '主题',
	'System': '跟随系统',
	'Light': '浅色',
	'Dark': '深色',
	'API Key': 'API 密钥',
	'System Message': '系统提示词',
	'Show system message': '显示系统提示词',
	'Paste long text to file length': '长文本转文件的长度',
	'Send message on Enter': '回车发送消息',
	'Show microphone on empty input': '输入为空时显示麦克风',
	'Enable "Continue" button': '启用「继续」按钮',
	'Conversation title': '对话标题',
	'Use first non-empty line for the conversation title': '用第一行非空文本作标题',
	'Generate title with LLM': '用模型生成标题',
	'LLM title generation prompt': '标题生成提示词模板',
	'Copy text attachments as plain text': '文本附件按纯文本复制',
	'Parse PDF as image': 'PDF 按图片解析',
	'Maximum image resolution (megapixels)': '图片最大分辨率（百万像素）',
	'Show message generation statistics': '显示生成统计',
	'Show statistics for individual agentic turns': '显示每轮智能体统计',
	'Show thought in progress': '生成时展开思考过程',
	'Always show tool call content': '总是显示工具调用内容',
	'Render user content as Markdown': '用户消息按 Markdown 渲染',
	'Render thinking as Markdown': '思考内容按 Markdown 渲染',
	'Use full height code blocks': '代码块用完整高度',
	'Disable automatic scroll': '禁用自动滚动',
	'Always show sidebar on desktop': '桌面端总是显示侧边栏',
	'Conversation tabs': '对话标签页',
	'Show raw model names': '显示原始模型名',
	'Show model quantization information': '显示量化信息',
	'Show model tags': '显示模型标签',
	'Show organization name in model selector trigger': '模型选择按钮显示组织名',
	'Show build version information': '显示构建版本',
	'Show full path in mentions': '提及项显示完整路径',
	'MCP servers': 'MCP 服务器',
	'Built-in Windows tools': '内置 Windows 工具',
	'{n} native tools served by this server at /mcp': '本服务器在 /mcp 提供的 {n} 个原生工具',
	'input disabled': '输入已禁用',
	'dry run': '仅演练',
	'Agentic turns': '智能体轮数',
	'MCP request timeout (seconds)': 'MCP 请求超时（秒）',
	'Mention search depth': '提及搜索深度',
	'Temperature': '温度',
	'Dynamic temperature range': '动态温度范围',
	'Dynamic temperature exponent': '动态温度指数',
	'Top K': 'Top K',
	'Top P': 'Top P',
	'Min P': 'Min P',
	'XTC probability': 'XTC 概率',
	'XTC threshold': 'XTC 阈值',
	'Typical P': 'Typical P',
	'Max tokens': '最大 token 数',
	'Samplers': '采样器顺序',
	'Backend sampling': '后端采样',
	'Repeat last N': '重复惩罚窗口 N',
	'Repeat penalty': '重复惩罚',
	'Presence penalty': '出现惩罚',
	'Frequency penalty': '频率惩罚',
	'DRY multiplier': 'DRY 倍数',
	'DRY base': 'DRY 基数',
	'DRY allowed length': 'DRY 允许长度',
	'DRY penalty last N': 'DRY 惩罚窗口 N',
	'Pre-fill KV cache after response': '回复后预填 KV 缓存',
	'Disable reasoning content parsing': '禁用思考内容解析',
	'Exclude reasoning from context': '上下文中排除思考',
	'Enable raw output toggle': '启用原始输出开关',
	'JavaScript sandbox tool': 'JavaScript 沙箱工具',
	'Symbolic math (nerdamer)': '符号计算（nerdamer）',
	'Custom JSON': '自定义 JSON',
	'Custom CSS': '自定义 CSS',
	'Save settings': '保存设置',
	'Reset to default': '恢复默认',

	// ---------- 设置：说明文字 ----------
	'Choose the color theme for the interface. You can choose between System (follows your device settings), Light, or Dark.':
		'选择界面配色。可选「跟随系统」（跟随设备设置）、浅色或深色。',
	'The starting message that defines how model should behave.': '定义模型行为方式的起始提示词。',
	'Display the system message at the top of each conversation.': '在每段对话顶部显示系统提示词。',
	'On pasting long text, it will be converted to a file. You can control the file length by setting the value of this parameter. Value 0 means disable.':
		'粘贴的长文本会自动转成文件，这里设置触发长度；0 表示关闭。',
	'Use Enter to send messages and Shift + Enter for new lines. When disabled, use Ctrl/Cmd + Enter.':
		'用回车发送消息、Shift+Enter 换行；关闭后改用 Ctrl/Cmd+Enter 发送。',
	'Automatically show microphone button instead of send button when textarea is empty for models with audio modality support.':
		'对支持音频的模型，输入框为空时自动显示麦克风按钮而不是发送按钮。',
	'Enable "Continue" button for assistant messages, including reasoning models.':
		'为助手消息（含推理模型）启用「继续」按钮。',
	'Choose how conversation titles are generated. The first non-empty line uses a fast deterministic rule; the LLM option uses a model-generated title from the first message exchange.':
		'选择对话标题的生成方式：第一行非空文本（快速规则），或用模型根据首次往返生成。',
	'Optional template for the title generation prompt. Use {{USER}} for the user message and {{ASSISTANT}} for the assistant message.':
		'标题生成提示词模板（可选）：{{USER}} 代表用户消息，{{ASSISTANT}} 代表助手消息。',
	'Counterpart of the conversation title radio; stored and synced without a dedicated UI field.':
		'与标题生成方式单选配套保存，不单独提供界面。',
	'When copying a message with text attachments, combine them into a single plain text string instead of a special format that can be pasted back as attachments.':
		'复制带文本附件的消息时合并成一段纯文本，而不是可再粘贴为附件的特殊格式。',
	'Parse PDF as image instead of text. Automatically falls back to text processing for non-vision models.':
		'PDF 按图片解析而不是文本；非视觉模型会自动回退到文本解析。',
	'Images larger than this will be resized before sending to server. Set to 0 to disable.':
		'超过该分辨率的图片会先缩小再发给服务端；0 表示不限制。',
	'Display generation statistics (tokens/second, token count, duration) below each assistant message.':
		'在每条助手消息下方显示生成统计（速度、token 数、耗时）。',
	'Display per-turn statistics (tokens, duration) under each turn in agentic responses. Shown only when "Show message generation statistics" is enabled.':
		'在智能体回复的每一轮下方显示统计，仅在开启「显示生成统计」时生效。',
	'Expand thought process by default when generating messages.': '生成消息时默认展开思考过程。',
	'Automatically expand tool call details while executing and keep them expanded after completion.':
		'工具调用执行时自动展开细节，完成后保持展开。',
	'Render user messages using markdown formatting in the chat. Turn this off to keep a message exactly as typed; @-mention badges show either way.':
		'用户消息按 Markdown 渲染；关闭后完全按原样显示（@ 提及标记不受影响）。',
	'Render the reasoning/thinking block content as formatted Markdown instead of plain text.':
		'思考内容按 Markdown 渲染，而不是纯文本。',
	'Always display code blocks at their full natural height, overriding any height limits.':
		'代码块总是按完整高度显示，不受高度限制。',
	'Disable automatic scrolling while messages stream so you can control the viewport position manually.':
		'流式输出时禁用自动滚动，由你手动控制视图位置。',
	'Always keep the sidebar visible on desktop instead of auto-hiding it.':
		'桌面端始终显示侧边栏，不自动隐藏。',
	'Show open chats as browser-style tabs above the conversation, one per open chat. When disabled, only one chat is shown at a time.':
		'把打开的对话显示成浏览器式标签页；关闭后一次只显示一个对话。',
	'Display full raw model identifiers (e.g. "ggml-org/GLM-4.7-Flash-GGUF:Q8_0") instead of parsed names with badges.':
		'显示完整原始模型标识（如 "ggml-org/GLM-4.7-Flash-GGUF:Q8_0"），而不是解析后的名称与标签。',
	'Display quantization badges (e.g. Q8_0, Q4_K_M) next to model names throughout the interface.':
		'在界面各处显示量化标签（如 Q8_0、Q4_K_M）。',
	'Display model tags (e.g. "vision", "reasoning") next to model names throughout the interface.':
		'在界面各处显示模型标签（如「视觉」「推理」）。',
	'Display the organization name in the model selector trigger button.': '在模型选择按钮中显示组织名。',
	'Display the current build version in the bottom-right corner of the interface.':
		'在界面右下角显示当前构建版本。',
	'Display the full file system path inside file and folder @-mention badges instead of just the file or folder name.':
		'文件/文件夹的 @ 提及标记里显示完整路径。',
	'Configure MCP servers as a JSON list. Use the form in the MCP Client settings section to edit.':
		'用 JSON 列表配置 MCP 服务器；也可在「MCP 客户端」区块用表单编辑。',
	'Maximum number of tool execution cycles before stopping (prevents infinite loops).':
		'工具最多连续执行多少轮后停止（防止死循环）。',
	'Timeout for individual MCP tool calls.': '单次 MCP 工具调用的超时时间。',
	'How many directory levels below the working directory the @-mention file search descends. Larger values surface deeply nested files but take longer on large trees.':
		'@ 提及的文件搜索向下遍历多少层目录；值越大越能搜到深层文件，但大目录会更慢。',
	'Controls the randomness of the generated text by affecting the probability distribution of the output tokens. Higher = more random, lower = more focused.':
		'控制生成文本的随机性；值越高越随机，越低越稳定。',
	'Addon for the temperature sampler. The added value to the range of dynamic temperature, which adjusts probabilities by entropy of tokens.':
		'温度采样的补充参数：动态温度区间幅度，按 token 熵调整概率。',
	'Addon for the temperature sampler. Smoothes out the probability redistribution based on the most probable token.':
		'温度采样的补充参数：按最可能 token 平滑概率重分配。',
	'Keeps only k top tokens.': '只保留概率最高的 k 个 token。',
	'Limits tokens to those that together have a cumulative probability of at least p':
		'只保留累计概率达到 p 的 token。',
	'Limits tokens based on the minimum probability for a token to be considered, relative to the probability of the most likely token.':
		'按相对最高概率的最小概率阈值筛选 token。',
	'XTC sampler cuts out top tokens; this parameter controls the chance of cutting tokens at all. 0 disables XTC.':
		'XTC 采样会剔除部分高概率 token；此参数控制剔除概率，0 表示关闭。',
	'XTC sampler cuts out top tokens; this parameter controls the token probability that is required to cut that token.':
		'XTC 采样中，达到该概率的 token 才会被剔除。',
	'Sorts and limits tokens based on the difference between log-probability and entropy.':
		'按对数概率与熵之差排序并筛选 token。',
	'The maximum number of token per output. Use -1 for infinite (no limit).':
		'每次输出的最大 token 数；-1 表示不限制。',
	'The order at which samplers are applied, in simplified way. Default is "top_k;typ_p;top_p;min_p;temperature": top_k->typ_p->top_p->min_p->temperature':
		'采样器应用顺序（简化写法）。默认 "top_k;typ_p;top_p;min_p;temperature"。',
	'Enable backend-based samplers. When enabled, supported samplers run on the accelerator backend for faster sampling.':
		'启用后端采样：支持的采样器在加速后端执行，采样更快。',
	'Last n tokens to consider for penalizing repetition': '重复惩罚只考虑最近 n 个 token。',
	'Controls the repetition of token sequences in the generated text': '控制生成文本中 token 序列的重复程度。',
	'Limits tokens based on whether they appear in the output or not.': '按 token 是否已出现过来筛选。',
	'Limits tokens based on how often they appear in the output.': '按 token 出现频率筛选。',
	'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets the DRY sampling multiplier.':
		'DRY 采样可在长上下文中抑制重复；此参数是 DRY 倍数。',
	'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets the DRY sampling base value.':
		'DRY 采样的基数。',
	'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets the allowed length for DRY sampling.':
		'DRY 采样允许的重复长度。',
	'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets DRY penalty for the last n tokens.':
		'DRY 对最近 n 个 token 的惩罚强度。',
	'After each response, re-submit the conversation to pre-fill the server KV cache. Makes the next turn faster since the prompt is already encoded while you read the response.':
		'每次回复后重新提交对话以预填服务端 KV 缓存，下一轮更快（你阅读时提示词已编码完成）。',
	'Send reasoning_format=none so the server returns thinking tokens inline instead of extracting them into a separate field.':
		'发送 reasoning_format=none，让服务端把思考 token 内联返回，而不是拆到单独字段。',
	'Strip thinking from previous messages before sending. When off, thinking is sent back via the reasoning_content field so the model sees its own chain-of-thought across turns.':
		'发送前去掉历史消息里的思考内容；关闭时思考通过 reasoning_content 回传，让模型看到自己上轮的推理。',
	'Show toggle button to display messages as plain text instead of Markdown-formatted content':
		'显示切换按钮，把消息按纯文本展示而不是 Markdown 渲染。',
	'Expose a run_javascript tool to the model. Code runs in a Web Worker inside a sandboxed iframe with an opaque origin, isolated from the WebUI and its API, with a hard timeout.':
		'给模型提供 run_javascript 工具：代码在沙箱 iframe 的 Web Worker 中运行，与界面及接口隔离，并有强制超时。',
	'Pre-load nerdamer in the sandbox for symbolic computation: simplify, diff, integrate, solve, and more. Requires "JavaScript sandbox tool" to be enabled.':
		'在沙箱中预加载 nerdamer 做符号计算（化简、求导、积分、求解等），需先启用「JavaScript 沙箱工具」。',
	'Custom JSON parameters to send to the API. Must be valid JSON format.':
		'发给接口的自定义 JSON 参数，必须是合法 JSON。',
	'CSS injected into the page at runtime. Set it here, or ship it server side via the --ui-config customCss field.':
		'运行时注入页面的 CSS；也可由服务端 --ui-config 的 customCss 下发。'
};

function detect(): Locale {
	if (typeof window === 'undefined') return 'en';
	try {
		const q = new URLSearchParams(window.location.search).get('lang');
		const saved = window.localStorage.getItem('lumina-locale');
		const raw = (q || saved || navigator.language || 'en').toLowerCase();
		return raw.startsWith('zh') ? 'zh' : 'en';
	} catch {
		return 'en';
	}
}

/** 当前界面语言：?lang= > localStorage > 系统语言 */
export const locale: Locale = detect();

/** 取译文：命中词典返回中文，否则原样返回英文（漏翻只会露出英文，不会白屏）。 */
const DICT: Record<string, string> = { ...ZH, ...ZH_UI };

export function t(text: string): string {
	return locale === 'zh' ? (DICT[text] ?? text) : text;
}

/** 带变量的译文，如 tVar('已删除 {n} 个对话', { n: 3 }) */
export function tVar(text: string, vars: Record<string, string | number>): string {
	let out = t(text);
	for (const [k, v] of Object.entries(vars)) out = out.split('{' + k + '}').join(String(v));
	return out;
}
