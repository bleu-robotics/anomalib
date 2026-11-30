// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Button, dimensionValue, Flex, Loading, Text, View } from '@geti-ui/ui';
import { Refresh } from '@geti-ui/ui/icons';
import { useActivatePipeline } from 'src/hooks/use-pipeline.hook';
import { useProjectIdentifier } from 'src/hooks/use-project-identifier.hook';

import { useStreamConnection } from '../../../components/stream/stream-connection-provider';
import { PlayStreamButton } from './play-stream-button/play-stream-button.component';
import { Stream } from './stream/stream.component';

const RECONNECT_CLEANUP_DELAY_MS = 300; // Delay to allow stream connection cleanup to complete before reconnecting

export const StreamContainer = ({ hasActiveProject }: { hasActiveProject: boolean }) => {
    const { projectId } = useProjectIdentifier();
    const { start, stop, status } = useStreamConnection();
    const activatePipeline = useActivatePipeline({ onSuccess: start });

    const handleReconnect = async () => {
        try {
            // Stop the old connection first to clean it up
            await stop();
            // Wait for cleanup to complete and status to update to 'idle'
            await new Promise((resolve) => setTimeout(resolve, RECONNECT_CLEANUP_DELAY_MS));

            await start();
        } catch (error) {
            console.error('Failed to reconnect stream:', error);
        }
    };

    // Streaming needs an active pipeline, but not a model: without one, the source is previewed as is
    const handleActivate = () => {
        activatePipeline.mutate({ params: { path: { project_id: projectId } } });
    };

    if (activatePipeline.isPending) {
        return (
            <View backgroundColor={'gray-200'} width='90%' height='90%'>
                <Flex alignItems={'center'} justifyContent={'center'} height='100%'>
                    <Loading mode='inline' />
                </Flex>
            </View>
        );
    }

    if (!hasActiveProject) {
        return <PlayStreamButton onStart={handleActivate} />;
    }

    return (
        <>
            {status === 'idle' && <PlayStreamButton onStart={start} />}

            {(status === 'disconnected' || status === 'failed') && (
                <View backgroundColor={'gray-200'} width='90%' height='90%'>
                    <Flex
                        alignItems={'center'}
                        justifyContent={'center'}
                        height='100%'
                        direction='column'
                        gap='size-200'
                    >
                        <Text>Stream disconnected</Text>
                        <Button onPress={handleReconnect} aria-label={'Reconnect stream'} variant='primary'>
                            <Refresh style={{ marginInlineEnd: dimensionValue('size-100') }} />
                            Reconnect
                        </Button>
                    </Flex>
                </View>
            )}

            {(status === 'connecting' || status === 'connected') && <Stream />}
        </>
    );
};
