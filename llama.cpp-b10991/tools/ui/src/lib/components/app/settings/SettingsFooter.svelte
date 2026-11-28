<script lang="ts">
	import { t } from '$lib/i18n';
	import { RotateCcw } from '@lucide/svelte';
	import * as AlertDialog from '$lib/components/ui/alert-dialog';
	import { Button } from '$lib/components/ui/button';
	import { settingsStore } from '$lib/stores';

	interface Props {
		onReset?: () => void;
		onSave?: () => void;
	}

	let { onReset, onSave }: Props = $props();

	let showResetDialog = $state(false);

	function handleResetClick() {
		showResetDialog = true;
	}

	function handleConfirmReset() {
		settingsStore.forceSyncWithServerDefaults();
		onReset?.();

		showResetDialog = false;
	}

	function handleSave() {
		onSave?.();
	}
</script>

<div class="z-10 flex w-full shrink-0 justify-between border-t border-border/40 bg-background/95 px-4 pt-3 pb-3 backdrop-blur">
	<div class="flex gap-2">
		<Button onclick={handleResetClick} variant="outline">
			<RotateCcw class="h-3 w-3" />{t('Reset to default')}</Button>
	</div>

	<Button onclick={handleSave}>{t('Save settings')}</Button>
</div>

<AlertDialog.Root bind:open={showResetDialog}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>{t('Reset Settings to Default')}</AlertDialog.Title>

			<AlertDialog.Description>
				{t('确定要恢复所有设置为默认值吗？这会按服务端 /props 返回的值重置全部参数，并清除你的自定义配置。')}
			</AlertDialog.Description>
		</AlertDialog.Header>

		<AlertDialog.Footer>
			<AlertDialog.Cancel>{t('Cancel')}</AlertDialog.Cancel>

			<AlertDialog.Action onclick={handleConfirmReset}>{t('Reset to Default')}</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
