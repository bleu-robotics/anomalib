import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { getMockedMetrics } from 'mocks/mock-metrics';
import { HttpResponse } from 'msw';
import { MemoryRouter, Route, Routes } from 'react-router';
import { SchemaPipeline } from 'src/api/openapi-spec';
import { http } from 'src/api/utils';
import { ZoomProvider } from 'src/components/zoom/zoom';
import { server } from 'src/msw-node-setup';

import { getMockedPipeline } from '../../../../mocks/mock-pipeline';
import { StreamConnectionState, useStreamConnection } from '../../../components/stream/stream-connection-provider';
import { StreamContainer } from './stream-container';

vi.mock('../../../components/stream/stream-connection-provider', () => ({
    useStreamConnection: vi.fn(),
}));

describe('StreamContainer', () => {
    const mockPipelineActions = (activateStatus: 204 | 409 = 204) => {
        const activateSpy = vi.fn();
        const runSpy = vi.fn();

        server.use(
            http.post('/api/projects/{project_id}/pipeline:activate', ({ params }) => {
                activateSpy(params.project_id);
                return activateStatus === 204
                    ? new HttpResponse(null, { status: 204 })
                    : HttpResponse.json({}, { status: 409 });
            }),
            http.post('/api/projects/{project_id}/pipeline:run', () => {
                runSpy();
                return new HttpResponse(null, { status: 204 });
            })
        );

        return { activateSpy, runSpy };
    };

    const renderApp = ({
        streamConfig = {},
        pipelineConfig = {},
        hasActiveProject = true,
    }: {
        streamConfig?: Partial<StreamConnectionState>;
        pipelineConfig?: Partial<SchemaPipeline>;
        hasActiveProject?: boolean;
    }) => {
        vi.mocked(useStreamConnection).mockReturnValue({
            stop: vi.fn(),
            start: vi.fn(),
            status: 'idle',
            streamUrl: null,
            setStatus: vi.fn(),
            ...streamConfig,
        });

        server.use(
            http.get('/api/projects/{project_id}/pipeline', ({ response }) =>
                response(200).json(getMockedPipeline(pipelineConfig))
            ),
            http.get('/api/projects/{project_id}/pipeline/metrics', ({ response }) =>
                response(200).json(getMockedMetrics({}))
            )
        );

        render(
            <QueryClientProvider client={new QueryClient()}>
                <ZoomProvider>
                    <MemoryRouter initialEntries={['/projects/123/inspect/stream']}>
                        <Routes>
                            <Route
                                path='/projects/:projectId/inspect/stream'
                                element={<StreamContainer hasActiveProject={hasActiveProject} />}
                            />
                        </Routes>
                    </MemoryRouter>
                </ZoomProvider>
            </QueryClientProvider>
        );
    };

    describe('Start stream button', () => {
        it('starts the stream when clicked', async () => {
            const mockedStart = vi.fn();

            renderApp({
                streamConfig: { status: 'idle', start: mockedStart },
                pipelineConfig: { status: 'idle' },
            });

            const button = await screen.findByRole('button', { name: /Start stream/i });
            await userEvent.click(button);

            expect(mockedStart).toHaveBeenCalled();
        });

        it('activates the project before starting the stream when there is no active project', async () => {
            const mockedStart = vi.fn();
            const { activateSpy, runSpy } = mockPipelineActions();

            renderApp({
                streamConfig: { status: 'idle', start: mockedStart },
                pipelineConfig: { status: 'idle', model: undefined },
                hasActiveProject: false,
            });

            await userEvent.click(await screen.findByRole('button', { name: /Start stream/i }));

            await waitFor(() => expect(mockedStart).toHaveBeenCalledTimes(1));
            expect(activateSpy).toHaveBeenCalledWith('123');
            expect(runSpy).not.toHaveBeenCalled();
        });

        it('does not start the stream when the project cannot be activated', async () => {
            const mockedStart = vi.fn();
            const { activateSpy } = mockPipelineActions(409);

            renderApp({
                streamConfig: { status: 'idle', start: mockedStart },
                pipelineConfig: { status: 'idle' },
                hasActiveProject: false,
            });

            await userEvent.click(await screen.findByRole('button', { name: /Start stream/i }));

            await waitFor(() => expect(activateSpy).toHaveBeenCalled());
            expect(await screen.findByRole('button', { name: /Start stream/i })).toBeEnabled();
            expect(mockedStart).not.toHaveBeenCalled();
        });
    });

    it('reconnects the preview of a project without a model', async () => {
        const mockedStart = vi.fn();
        const mockedStop = vi.fn();
        const { runSpy } = mockPipelineActions();

        renderApp({
            streamConfig: { status: 'disconnected', start: mockedStart, stop: mockedStop },
            pipelineConfig: { status: 'active', model: undefined },
        });

        await userEvent.click(await screen.findByRole('button', { name: /Reconnect stream/i }));

        await waitFor(() => expect(mockedStart).toHaveBeenCalledTimes(1));
        expect(mockedStop).toHaveBeenCalledTimes(1);
        expect(runSpy).not.toHaveBeenCalled();
    });

    it('renders stream while connecting', async () => {
        renderApp({ streamConfig: { status: 'connecting', streamUrl: '/api/stream' } });

        expect(await screen.findByLabelText('stream player')).toBeVisible();
    });

    it('renders stream when connected', async () => {
        renderApp({ streamConfig: { status: 'connected', streamUrl: '/api/stream' } });

        expect(await screen.findByLabelText('stream player')).toBeVisible();
    });
});
