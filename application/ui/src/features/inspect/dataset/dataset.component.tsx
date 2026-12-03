// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Suspense, useState } from 'react';

import { Flex, Heading, Item, Loading, TabList, Tabs, Text, View, type Key } from '@geti-ui/ui';
import { useQueryState } from 'nuqs';

import { TrainModelButton } from '../train-model/train-model-button/train-model-button.component';
import { DatasetList } from './dataset-list.component';
import { ExportDataset } from './export-dataset.component';
import { useMediaCount } from './hooks/use-media-count.hook';
import { UploadImages } from './upload-images.component';

const NORMAL = 'normal';
const ANOMALOUS = 'anomalous';

export const Dataset = () => {
    const [label, setLabel] = useState<Key>(NORMAL);
    const [, setSelectedMediaItemId] = useQueryState('selectedMediaItemId');
    const normalCount = useMediaCount(false);
    const anomalousCount = useMediaCount(true);
    const isAnomalous = label === ANOMALOUS;

    const handleLabelChange = (newLabel: Key) => {
        setSelectedMediaItemId(null);
        setLabel(newLabel);
    };

    return (
        <Flex direction={'column'} height={'100%'}>
            <Heading margin={0}>
                <Flex justifyContent={'space-between'}>
                    Dataset
                    <Flex gap='size-200'>
                        <UploadImages isAnomalous={isAnomalous} />
                        <ExportDataset isDisabled={!normalCount && !anomalousCount} />
                        <TrainModelButton />
                    </Flex>
                </Flex>
            </Heading>
            <Tabs aria-label='Image label' selectedKey={label} onSelectionChange={handleLabelChange}>
                <TabList>
                    <Item key={NORMAL} textValue='Normal'>
                        <Text>Normal{normalCount !== undefined && ` (${normalCount})`}</Text>
                    </Item>
                    <Item key={ANOMALOUS} textValue='Anomalous'>
                        <Text>Anomalous{anomalousCount !== undefined && ` (${anomalousCount})`}</Text>
                    </Item>
                </TabList>
            </Tabs>
            <Suspense fallback={<Loading mode={'inline'} />}>
                <View flex={1} padding={'size-300'} minHeight={0}>
                    <Flex direction={'column'} height={'100%'} gap={'size-300'}>
                        <DatasetList key={label} isAnomalous={isAnomalous} />
                    </Flex>
                </View>
            </Suspense>
        </Flex>
    );
};
