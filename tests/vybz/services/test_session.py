"""
tests/vybz/services/test_session.py

Unit tests for the SessionManager service.
Verifies multi-agent state management, chat creation, and context refreshing.
"""
import pytest
from unittest.mock import MagicMock, patch

from vybz.services.session import SessionManager
from vybz.agent import Agent
from vybz.context_engine import CodeBase

class TestSessionManager:

    @pytest.fixture
    def mock_provider(self):
        """Mocks the LLM Provider."""
        provider = MagicMock()
        mock_chat = MagicMock()
        mock_chat2 = MagicMock()
        provider.create_chat.side_effect = [mock_chat, mock_chat2]
        provider.get_history.return_value = []
        return provider

    @pytest.fixture
    def mock_client(self):
        """Mocks the provider client."""
        return MagicMock()

    @pytest.fixture
    def mock_agent_a(self):
        """Returns a primary mock agent."""
        agent = MagicMock(spec=Agent)
        agent.id = "agent-a"
        agent.name = "Agent A"
        return agent

    @pytest.fixture
    def mock_agent_b(self):
        """Returns a secondary mock agent."""
        agent = MagicMock(spec=Agent)
        agent.id = "agent-b"
        agent.name = "Agent B"
        return agent

    @pytest.fixture
    def mock_codebase(self):
        """Returns a mock CodeBase."""
        cb = MagicMock(spec=CodeBase)
        cb.root_path = "/tmp/fake/root"
        return cb

    @pytest.fixture
    def manager(self, mock_provider, mock_client, mock_agent_a, mock_codebase):
        """Returns an initialized SessionManager instance with dependencies patched."""
        with patch("vybz.services.session.ContextAssembler") as mock_assembler:
            mock_assembler.build_system_instruction.return_value = "System Prompt"
            return SessionManager(
                provider=mock_provider,
                client=mock_client,
                model_id="test-model",
                initial_agent=mock_agent_a,
                codebase=mock_codebase
            )

    def test_init_activates_initial_session(self, manager, mock_provider, mock_agent_a):
        """Verify __init__ immediately creates a chat for the initial agent."""
        # Assert active pointers
        assert manager.active_agent == mock_agent_a
        assert manager.active_chat is not None
        assert "agent-a" in manager.sessions

        # Verify provider.create_chat was called
        mock_provider.create_chat.assert_called_once()
        _, kwargs = mock_provider.create_chat.call_args
        assert kwargs["model"] == "test-model"
        assert kwargs["system_instruction"] == "System Prompt"
        assert kwargs["temperature"] == 0.7

    def test_switch_agent_new_session(self, manager, mock_provider, mock_agent_b):
        """Verify switching to a new agent creates a new session."""
        # Arrange
        with patch("vybz.services.session.Squad") as mock_squad:
            mock_squad.get_agent.return_value = mock_agent_b

            # Act
            returned_agent = manager.switch_agent("agent-b")

        # Assert
        assert returned_agent == mock_agent_b
        assert manager.active_agent == mock_agent_b
        assert "agent-b" in manager.sessions
        # Should have called create_chat twice now (once for A in init, once for B)
        assert mock_provider.create_chat.call_count == 2

    def test_switch_agent_existing_session(self, manager, mock_provider, mock_agent_a):
        """Verify switching back to an existing agent reuses the session."""
        # Arrange - Switch to A (who is already active/loaded from init)
        with patch("vybz.services.session.Squad") as mock_squad:
            mock_squad.get_agent.return_value = mock_agent_a

            # Act
            manager.switch_agent("agent-a")

        # Assert
        # Should NOT call create_chat again (count remains 1 from init)
        assert mock_provider.create_chat.call_count == 1
        assert manager.active_agent == mock_agent_a

    def test_switch_agent_lookup_failure(self, manager):
        """Verify ValueError bubbles up if Squad fails."""
        with patch("vybz.services.session.Squad") as mock_squad:
            mock_squad.get_agent.side_effect = ValueError("Agent not found")

            with pytest.raises(ValueError):
                manager.switch_agent("ghost-agent")

    def test_refresh_context_rebuilds_sessions(self, manager, mock_provider, mock_agent_a, mock_codebase):
        """
        Verify refresh_context:
        1. Re-snapshots CodeBase.
        2. Iterates sessions.
        3. Extracts history.
        4. Creates new chat objects.
        """
        # Arrange
        mock_history = [{"role": "user", "content": "Hi"}]
        mock_provider.get_history.return_value = mock_history

        # Reset side_effect so create_chat returns a new mock for the refresh
        mock_provider.create_chat.side_effect = None
        mock_provider.create_chat.return_value = MagicMock()

        # Mock CodeBase constructor to verify re-instantiation
        with patch("vybz.services.session.CodeBase", return_value=mock_codebase) as MockCodeBaseClass, \
             patch("vybz.services.session.Squad") as mock_squad:

            # Squad needs to return the agent object during rebuild loop
            mock_squad.get_agent.return_value = mock_agent_a

            # Act
            count = manager.refresh_context()

            # Assert
            assert count == 1
            # CodeBase should be re-initialized
            MockCodeBaseClass.assert_called_with(mock_codebase.root_path)

            # Provider.create_chat should be called again (Init + Refresh = 2)
            assert mock_provider.create_chat.call_count == 2

            # Verify history was passed to the new chat
            _, kwargs = mock_provider.create_chat.call_args
            assert kwargs["history"] == mock_history

    def test_refresh_context_handles_errors(self, manager, mock_provider):
        """Verify that a failure in one session refresh doesn't crash the method."""
        # Arrange
        mock_provider.get_history.side_effect = Exception("API Error")

        # Act
        with patch("vybz.services.session.CodeBase"), \
             patch("vybz.services.session.ui") as mock_ui:

            count = manager.refresh_context()

        # Assert
        assert count == 0 # No sessions successfully refreshed
        mock_ui.print_error.assert_called() # Error logged

    def test_load_file_success(self, manager, tmp_path):
        """Verify load_file reads content and updates manual_context."""
        # Arrange
        target_file = tmp_path / "secrets.txt"
        target_file.write_text("Secret Data", encoding="utf-8")

        # Act
        result = manager.load_file(str(target_file))

        # Assert
        assert result == str(target_file)
        assert str(target_file) in manager.manual_context
        assert manager.manual_context[str(target_file)] == "Secret Data"

    def test_load_file_not_found(self, manager):
        """Verify load_file raises FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            manager.load_file("/non/existent/path")

    def test_create_chat_passes_manual_context(self, manager, mock_agent_a):
        """Verify that manual context is passed to the prompt assembler."""
        # Arrange
        manager.manual_context = {"/path/to/file": "content"}

        with patch("vybz.services.session.ContextAssembler") as mock_assembler:
            # Act
            manager._create_chat(mock_agent_a)

            # Assert
            mock_assembler.build_system_instruction.assert_called_with(
                mock_agent_a,
                manager.codebase,
                manager.manual_context
            )

    def test_send_message_stream(self, manager, mock_provider):
        """Verify send_message_stream delegates to provider."""
        # Arrange
        mock_provider.send_message_stream.return_value = iter(["Hello", " World"])

        # Act
        chunks = list(manager.send_message_stream("Hi"))

        # Assert
        assert chunks == ["Hello", " World"]
        mock_provider.send_message_stream.assert_called_with(manager.active_chat, "Hi")

    def test_send_message_stream_no_chat(self, manager):
        """Verify send_message_stream raises when no active chat."""
        manager.active_chat = None

        with pytest.raises(RuntimeError, match="No active chat session"):
            list(manager.send_message_stream("Hi"))
