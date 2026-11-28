<script>
	import logoMark from '$lib/assets/logo.svg?raw';
	let { class: className = '', style = '' } = $props();
</script>

<div class={className} {style}>
	{@html logoMark}
</div>

<style>
	/* svg 里是内嵌位图，铺满外层 div（尺寸由调用处的 class 决定：h-8 w-8 等） */
	div {
		display: block;
	}
	div :global(svg) {
		display: block;
		width: 100%;
		height: 100%;
	}
</style>
